from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.utils.extmath import randomized_svd

from .provenance import digest_json, sha256_file


def mojito_gcca_anchor(
    pca_blocks: dict[str, np.ndarray],
    n_components: int,
    seed: int,
) -> np.ndarray:
    """Return a deterministic MAXVAR-GCCA consensus of low-dimensional views.

    Each view is standardized and reduced to an orthonormal column basis.  The
    leading left singular vectors of the concatenated bases maximize the summed
    squared correlations with all views, which is the MAXVAR-GCCA objective.
    """

    if len(pca_blocks) < 2:
        raise ValueError("GCCA requires at least two views")
    row_counts = {np.asarray(block).shape[0] for block in pca_blocks.values()}
    if len(row_counts) != 1:
        raise ValueError("All GCCA views must contain the same cells")
    bases = []
    for name in sorted(pca_blocks):
        block = np.asarray(pca_blocks[name], dtype=np.float64)
        if block.ndim != 2 or block.shape[1] == 0:
            raise ValueError(f"Invalid GCCA block: {name}")
        block = (block - block.mean(axis=0)) / np.maximum(
            block.std(axis=0), 1e-8
        )
        basis, _ = np.linalg.qr(block, mode="reduced")
        bases.append(basis)
    joined = np.concatenate(bases, axis=1)
    maximum = min(joined.shape)
    if not 1 <= int(n_components) <= maximum:
        raise ValueError(
            f"n_components must lie in [1, {maximum}], got {n_components}"
        )
    left, _, _ = randomized_svd(
        joined,
        n_components=int(n_components),
        random_state=int(seed),
        n_iter=7,
    )
    # Standardized columns make anchor scale independent of cell count.
    left = left - left.mean(axis=0, keepdims=True)
    left = left / np.maximum(left.std(axis=0, keepdims=True), 1e-8)
    return left.astype(np.float32)


class PreparedDataset:
    """Lazy batch reader for a frozen scMeReg-Full preprocessing directory."""

    def __init__(
        self,
        directory: str | Path,
        *,
        latent_dim: int,
        seed: int,
        beta_prior_strength: float = 10.0,
        cell_graph_directory: str | Path | None = None,
        inactive_methylation_views: Iterable[str] = (),
        anchor_views: Iterable[str] = (
            "rna",
            "promoter_mCG",
            "gene_body_mCG",
        ),
    ) -> None:
        self.directory = Path(directory)
        if not (self.directory / "PREPROCESSING_COMPLETE").is_file():
            raise ValueError(
                f"Preprocessing is not marked complete: {self.directory}"
            )
        with (self.directory / "PREPROCESSING_REPORT.json").open(
            encoding="utf-8"
        ) as handle:
            self.report = json.load(handle)
        self.cell_ids = np.load(
            self.directory / "cell_ids.npy", allow_pickle=True
        )
        self.n_cells = int(self.cell_ids.size)
        self.rna_input = np.load(
            self.directory / "rna_input.npy", mmap_mode="r"
        )
        self.rna_counts = sp.load_npz(
            self.directory / "rna_counts.npz"
        ).tocsr()
        self.rna_library = np.load(
            self.directory / "rna_library.npy", mmap_mode="r"
        )
        self.rna_feature_ids = np.load(
            self.directory / "rna_feature_ids.npy", allow_pickle=True
        )
        self.methylation_views = sorted(self.report["views"])
        self.inactive_methylation_views = frozenset(
            inactive_methylation_views
        )
        unknown_inactive = self.inactive_methylation_views.difference(
            self.methylation_views
        )
        if unknown_inactive:
            raise ValueError(
                "inactive methylation views are absent from prepared data: "
                f"{sorted(unknown_inactive)}"
            )
        self.mc: dict[str, sp.csr_matrix] = {}
        self.cov: dict[str, sp.csr_matrix] = {}
        self.feature_ids: dict[str, np.ndarray] = {}
        self.feature_prior: dict[str, np.ndarray] = {}
        self.coverage_scale: dict[str, float] = {}
        self.total_coverage_median: dict[str, float] = {}
        for view in self.methylation_views:
            self.mc[view] = sp.load_npz(
                self.directory / f"{view}_mc.npz"
            ).tocsr()
            self.cov[view] = sp.load_npz(
                self.directory / f"{view}_cov.npz"
            ).tocsr()
            self.feature_ids[view] = np.load(
                self.directory / f"{view}_feature_ids.npy", allow_pickle=True
            )
            statistics = np.load(
                self.directory / f"{view}_hvf_statistics.npz"
            )
            self.feature_prior[view] = np.clip(
                statistics["mean_methylation"].astype(np.float32),
                1e-4,
                1.0 - 1e-4,
            )
            nonzero_coverage = self.cov[view].data
            scale = (
                float(np.percentile(nonzero_coverage, 95))
                if nonzero_coverage.size
                else 1.0
            )
            self.coverage_scale[view] = max(float(np.log1p(scale)), 1.0)
            cell_total = np.asarray(self.cov[view].sum(axis=1)).ravel()
            positive_cell_total = cell_total[cell_total > 0]
            self.total_coverage_median[view] = (
                float(np.median(positive_cell_total))
                if positive_cell_total.size
                else 1.0
            )
        self.beta_prior_strength = float(beta_prior_strength)
        self.anchor_views = tuple(anchor_views)
        self.anchor = self._load_or_create_anchor(
            latent_dim=int(latent_dim), seed=int(seed)
        )
        graph_directory = (
            self.directory
            if cell_graph_directory is None
            else Path(cell_graph_directory)
        )
        for filename in ("cell_graph_edge_index.npy", "cell_graph_edge_weight.npy"):
            if not (graph_directory / filename).is_file():
                raise FileNotFoundError(
                    f"Required cell graph artifact is missing: {graph_directory / filename}"
                )
        self.cell_graph_directory = graph_directory
        self.edge_index = np.load(
            graph_directory / "cell_graph_edge_index.npy", mmap_mode="r"
        )
        self.edge_weight = np.load(
            graph_directory / "cell_graph_edge_weight.npy", mmap_mode="r"
        )

    def restrict_cells(self, indices: np.ndarray) -> None:
        """Subset an in-memory reader, preserving frozen features/transforms.

        Graph endpoints are remapped; saved prepared artifacts are never edited.
        Input-control filtering calls this only for rows with no active coverage.
        """
        indices = np.asarray(indices, dtype=np.int64)
        if (indices.ndim != 1 or indices.size == 0 or np.any(indices < 0)
                or np.any(indices >= self.n_cells) or np.any(np.diff(indices) <= 0)):
            raise ValueError("cell indices must be non-empty, sorted, unique and in range")
        old_n = self.n_cells
        mapping = np.full(old_n, -1, dtype=np.int64)
        mapping[indices] = np.arange(len(indices))
        edges = np.asarray(self.edge_index)
        keep = (mapping[edges[0]] >= 0) & (mapping[edges[1]] >= 0)
        self.edge_index = mapping[edges[:, keep]]
        self.edge_weight = np.asarray(self.edge_weight)[keep].copy()
        self.source_cell_indices = getattr(self, 'source_cell_indices', np.arange(old_n))[indices]
        for name in ('cell_ids', 'rna_input', 'rna_library', 'anchor'):
            setattr(self, name, np.asarray(getattr(self, name))[indices])
        self.rna_counts = self.rna_counts[indices].tocsr()
        for view in self.methylation_views:
            self.mc[view] = self.mc[view][indices].tocsr()
            self.cov[view] = self.cov[view][indices].tocsr()
        self.n_cells = len(indices)

    @property
    def rna_features(self) -> int:
        return int(self.rna_input.shape[1])

    @property
    def methylation_features(self) -> dict[str, int]:
        return {
            view: int(self.mc[view].shape[1])
            for view in self.methylation_views
        }

    def _load_or_create_anchor(
        self, *, latent_dim: int, seed: int
    ) -> np.ndarray:
        if not self.anchor_views:
            return np.zeros((self.n_cells, latent_dim), dtype=np.float32)
        if len(set(self.anchor_views)) < 2:
            raise ValueError('GCCA requires at least two views')
        blocks = {}
        sources = {}
        for view in self.anchor_views:
            filename = (
                "rna_pca.npy" if view == "rna" else f"{view}_pca.npy"
            )
            candidate = self.directory / filename
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Required GCCA anchor view is missing: {candidate}"
                )
            blocks[view] = np.load(candidate, mmap_mode="r")
            sources[filename] = sha256_file(candidate)
        cell_path = self.directory / 'cell_ids.npy'
        if cell_path.is_file():
            sources['cell_ids.npy'] = sha256_file(cell_path)
        identity = {'version': 2, 'latent_dim': latent_dim, 'n_cells': self.n_cells,
                    'seed': seed, 'views': list(self.anchor_views), 'sources': sources}
        path = self.directory / f"mojito_gcca_anchor_{latent_dim}d_{digest_json(identity)[:20]}.npy"
        manifest = path.with_suffix('.json')
        if path.is_file() and manifest.is_file():
            saved = json.loads(manifest.read_text())
            if saved.get('identity') == identity and saved.get('sha256') == sha256_file(path):
                anchor = np.load(path, mmap_mode='r')
                if anchor.shape == (self.n_cells, latent_dim):
                    return anchor
        anchor = mojito_gcca_anchor(
            blocks, n_components=latent_dim, seed=seed
        )
        np.save(path, anchor)
        manifest.write_text(json.dumps({'identity': identity, 'sha256': sha256_file(path)},
                                       sort_keys=True, indent=2) + '\n')
        return np.load(path, mmap_mode="r")

    def get_batch(
        self,
        indices: np.ndarray,
        *,
        device: torch.device | str,
    ) -> dict[str, Any]:
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or indices.size == 0:
            raise ValueError("Batch indices must be a non-empty vector")
        tensor = lambda value: torch.as_tensor(  # noqa: E731
            np.asarray(value), dtype=torch.float32, device=device
        )
        rna_counts = self.rna_counts[indices].toarray().astype(
            np.float32, copy=False
        )
        batch: dict[str, Any] = {
            "indices": torch.as_tensor(
                indices, dtype=torch.long, device=device
            ),
            "rna_input": tensor(self.rna_input[indices]),
            "rna_counts": tensor(rna_counts),
            "rna_library": tensor(self.rna_library[indices]).reshape(-1, 1),
            "joint_anchor": tensor(self.anchor[indices]),
            "methylation": {},
        }
        for view in self.methylation_views:
            if view in self.inactive_methylation_views:
                batch["methylation"][view] = {
                    "reliability": torch.zeros(
                        (indices.size, 1),
                        dtype=torch.float32,
                        device=device,
                    )
                }
                continue
            mc = self.mc[view][indices].toarray().astype(
                np.float32, copy=False
            )
            cov = self.cov[view][indices].toarray().astype(
                np.float32, copy=False
            )
            prior = self.feature_prior[view][None, :]
            rate = (mc + self.beta_prior_strength * prior) / (
                cov + self.beta_prior_strength
            )
            coverage_input = np.clip(
                np.log1p(cov) / self.coverage_scale[view], 0.0, 1.0
            )
            observed_fraction = (cov > 0).mean(axis=1, keepdims=True)
            total_coverage = cov.sum(axis=1, keepdims=True)
            median_total = self.total_coverage_median[view]
            coverage_confidence = np.clip(
                np.log1p(total_coverage) / max(np.log1p(median_total), 1.0),
                0.0,
                2.0,
            )
            reliability = observed_fraction * np.sqrt(coverage_confidence)
            batch["methylation"][view] = {
                "mc": tensor(mc),
                "cov": tensor(cov),
                "rate_input": tensor(rate),
                "coverage_input": tensor(coverage_input),
                "reliability": tensor(reliability),
            }
        return batch

    def shuffled_batches(
        self,
        batch_size: int,
        *,
        rng: np.random.Generator,
    ) -> Iterable[np.ndarray]:
        order = rng.permutation(self.n_cells)
        for start in range(0, self.n_cells, int(batch_size)):
            yield order[start : start + int(batch_size)]

    def feature_links(self) -> dict[str, np.ndarray]:
        raw = np.load(self.directory / "feature_graph_gene_links.npy")
        with (self.directory / "feature_graph_view_index.json").open(
            encoding="utf-8"
        ) as handle:
            view_index = json.load(handle)
        links: dict[str, list[list[int]]] = {}
        for rna_index, view_code, methylation_index in raw:
            view = view_index[str(int(view_code))]
            if view not in self.methylation_views:
                continue
            links.setdefault(view, []).append(
                [int(rna_index), int(methylation_index)]
            )
        return {
            view: np.asarray(rows, dtype=np.int64)
            for view, rows in links.items()
        }

    def induced_graph(
        self, indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return local source/target indices and weights for an induced batch graph."""

        indices = np.asarray(indices, dtype=np.int64)
        local = np.full(self.n_cells, -1, dtype=np.int64)
        local[indices] = np.arange(indices.size)
        sources = np.asarray(self.edge_index[0])
        targets = np.asarray(self.edge_index[1])
        mask = (local[sources] >= 0) & (local[targets] >= 0)
        local_source = local[sources[mask]]
        local_target = local[targets[mask]]
        weights = self.edge_weight[mask]
        return (
            local_source.astype(np.int64, copy=False),
            local_target.astype(np.int64, copy=False),
            np.array(weights, dtype=np.float32, copy=True),
        )
