"""
Evaluation engine for SAS models and χ² hypersurface calculation.
Interfaces with sasmodels and sasdata, providing fast single, batch, and
parallel evaluations capable of processing 100,000+ parameter sets.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sasmodels.core import load_model
from sasmodels.data import Data1D as SasmodelsData1D
from sasmodels.direct_model import DirectModel


def load_kernel_model(model_name: str):
    """Load sasmodels kernel safely, supporting composite model definitions and aliases."""
    try:
        return load_model(model_name)
    except Exception:
        name = str(model_name).strip()
        if name in ("Hayter_CoreShellSphere", "hayter_coreshellsphere", "hayter_core_shell_sphere"):
            return load_model("power_law+core_shell_sphere@hayter_msa")
        elif name in ("Hard_CoreShellSphere", "hard_coreshellsphere", "hard_core_shell_sphere"):
            return load_model("power_law+core_shell_sphere@hardsphere")
        elif name in ("Sticky_Ellipsoids", "sticky_ellipsoids", "sticky_ellipsoid"):
            return load_model("power_law+ellipsoid@stickyhardsphere")
        elif name in ("Ellipsoid_Rasberry", "EllipsoidRasberry"):
            return load_model("ellipsoid+raspberry+power_law")
        raise


def prepare_sas_data(
    source: Any,
    qmin: Optional[float] = None,
    qmax: Optional[float] = None,
    default_error_fraction: float = 0.05,
) -> SasmodelsData1D:
    """
    Standardize data from various sources (file path, sasdata object, dictionary,
    or numpy arrays) into a sasmodels-compatible Data1D object.

    Args:
        source: File path, sasdata Data1D, sasmodels Data1D, dict, or tuple.
        qmin: Optional minimum Q cutoff.
        qmax: Optional maximum Q cutoff.
        default_error_fraction: Fractional uncertainty used if dy is missing or zero.

    Returns:
        SasmodelsData1D instance with valid finite data and positive errors.
    """
    if isinstance(source, str):
        if not os.path.exists(source):
            raise FileNotFoundError(f"SAS data file not found: {source}")
        loaded = None
        try:
            from sasdata.dataloader.loader import Loader

            loader = Loader()
            loaded = loader.load(source)
        except Exception:
            loaded = None

        if loaded:
            data_obj = loaded[0]
            if not hasattr(data_obj, "x") or not hasattr(data_obj, "y"):
                raise ValueError(
                    f"File '{source}' contains 2D data ({type(data_obj).__name__}). "
                    "Only 1D scattering curves (I(Q) vs Q) are supported."
                )
            x = np.asarray(data_obj.x, dtype=np.float64)
            y = np.asarray(data_obj.y, dtype=np.float64)
            dy = (
                np.asarray(data_obj.dy, dtype=np.float64)
                if getattr(data_obj, "dy", None) is not None
                else None
            )
            dx = (
                np.asarray(data_obj.dx, dtype=np.float64)
                if getattr(data_obj, "dx", None) is not None
                else None
            )
        else:
            # Fallback for ASCII files with arbitrary header text or non-standard comments
            numeric_rows = []
            with open(source, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    try:
                        row = [float(p) for p in parts[:4]]
                        if len(row) >= 2:
                            numeric_rows.append(row)
                    except ValueError:
                        continue
            if len(numeric_rows) < 2:
                raise ValueError(f"Could not extract numeric Q and I columns from {source}")
            min_cols = min(len(r) for r in numeric_rows)
            arr = np.array([r[:min_cols] for r in numeric_rows], dtype=np.float64)
            x = arr[:, 0]
            y = arr[:, 1]
            dy = arr[:, 2] if min_cols >= 3 else None
            dx = arr[:, 3] if min_cols >= 4 else None

    elif isinstance(source, SasmodelsData1D):
        x = np.asarray(source.x, dtype=np.float64)
        y = np.asarray(source.y, dtype=np.float64)
        dy = np.asarray(source.dy, dtype=np.float64) if source.dy is not None else None
        dx = np.asarray(source.dx, dtype=np.float64) if source.dx is not None else None

    elif hasattr(source, "x") and hasattr(source, "y"):
        # e.g., sasdata Data1D
        x = np.asarray(source.x, dtype=np.float64)
        y = np.asarray(source.y, dtype=np.float64)
        dy = np.asarray(source.dy, dtype=np.float64) if getattr(source, "dy", None) is not None else None
        dx = np.asarray(source.dx, dtype=np.float64) if getattr(source, "dx", None) is not None else None

    elif isinstance(source, dict):
        x = np.asarray(source["x" if "x" in source else "q"], dtype=np.float64)
        y = np.asarray(source["y" if "y" in source else "i"], dtype=np.float64)
        dy = np.asarray(source["dy" if "dy" in source else "di"], dtype=np.float64) if ("dy" in source or "di" in source) else None
        dx = np.asarray(source.get("dx", source.get("dq")), dtype=np.float64) if ("dx" in source or "dq" in source) else None

    elif isinstance(source, (tuple, list)) and len(source) >= 2:
        x = np.asarray(source[0], dtype=np.float64)
        y = np.asarray(source[1], dtype=np.float64)
        dy = np.asarray(source[2], dtype=np.float64) if len(source) >= 3 else None
        dx = np.asarray(source[3], dtype=np.float64) if len(source) >= 4 else None
    else:
        raise TypeError(f"Unsupported data source type: {type(source)}")

    # Clean non-finite and non-positive points
    valid_mask = np.isfinite(x) & np.isfinite(y) & (x > 0)
    if qmin is not None:
        valid_mask &= x >= qmin
    if qmax is not None:
        valid_mask &= x <= qmax

    x = x[valid_mask]
    y = y[valid_mask]

    if dy is not None:
        dy = dy[valid_mask]
        invalid_err = ~np.isfinite(dy) | (dy <= 0)
        dy[invalid_err] = np.maximum(np.abs(y[invalid_err]) * default_error_fraction, 1e-10)
    else:
        dy = np.maximum(np.abs(y) * default_error_fraction, 1e-10)

    if dx is not None:
        dx = dx[valid_mask]
        dx[~np.isfinite(dx) | (dx < 0)] = 0.0

    return SasmodelsData1D(x=x, y=y, dy=dy, dx=dx)


def generate_synthetic_data(
    model_name: str = "sphere",
    params: Optional[Dict[str, float]] = None,
    q: Optional[np.ndarray] = None,
    noise_level: float = 0.05,
    seed: int = 42,
) -> Tuple[SasmodelsData1D, Dict[str, float]]:
    """
    Generate synthetic SAS dataset for benchmark models.

    Args:
        model_name: Model identifier ('sphere', 'cylinder', 'ellipsoid', 'core_shell_sphere').
        params: Model parameters (defaults provided if None).
        q: Optional Q array (default log-spaced from 0.001 to 0.5 A^-1, 100 points).
        noise_level: Relative Gaussian noise added to simulated intensity.
        seed: Random seed for reproducibility.

    Returns:
        (SasmodelsData1D, true_parameters)
    """
    if q is None:
        q = np.logspace(-3, np.log10(0.5), 100)

    standard_defaults = {
        "sphere": {
            "radius": 50.0,
            "sld": 1.0,
            "sld_solvent": 6.0,
            "scale": 1.0,
            "background": 0.001,
        },
        "cylinder": {
            "radius": 20.0,
            "length": 200.0,
            "sld": 4.0,
            "sld_solvent": 1.0,
            "scale": 1.0,
            "background": 0.001,
        },
        "ellipsoid": {
            "radius_polar": 60.0,
            "radius_equatorial": 20.0,
            "sld": 4.0,
            "sld_solvent": 1.0,
            "scale": 1.0,
            "background": 0.001,
        },
        "core_shell_sphere": {
            "radius": 35.0,
            "thickness": 15.0,
            "sld_core": 1.0,
            "sld_shell": 2.5,
            "sld_solvent": 6.0,
            "scale": 1.0,
            "background": 0.001,
        },
        "barbell": {
            "radius_bell": 40.0,
            "radius": 15.0,
            "length": 150.0,
            "sld": 4.0,
            "sld_solvent": 1.0,
            "scale": 1.0,
            "background": 0.001,
        },
        "capped_cylinder": {
            "radius": 20.0,
            "radius_cap": 25.0,
            "length": 150.0,
            "sld": 4.0,
            "sld_solvent": 1.0,
            "scale": 1.0,
            "background": 0.001,
        },
        "Hayter_CoreShellSphere": {
            "A_scale": 1e-6,
            "A_power": 4.0,
            "B_scale": 1.0,
            "B_radius": 60.0,
            "B_thickness": 10.0,
            "B_sld_core": 1.0,
            "B_sld_shell": 2.0,
            "B_sld_solvent": 3.0,
            "B_volfraction": 0.0192,
            "B_charge": 19.0,
            "B_temperature": 318.16,
            "B_concentration_salt": 0.0,
            "B_dielectconst": 71.08,
            "B_structure_factor_mode": 1.0,
            "B_radius_effective_mode": 1.0,
            "scale": 1.0,
            "background": 0.001,
        },
        "Sticky_Ellipsoids": {
            "A_scale": 1e-6,
            "A_power": 4.0,
            "B_scale": 1.0,
            "B_sld": 4.0,
            "B_sld_solvent": 1.0,
            "B_radius_polar": 20.0,
            "B_radius_equatorial": 400.0,
            "B_volfraction": 0.2,
            "B_perturb": 0.05,
            "B_stickiness": 0.2,
            "B_structure_factor_mode": 1.0,
            "B_radius_effective_mode": 1.0,
            "scale": 1.0,
            "background": 0.001,
        },
        "Hard_CoreShellSphere": {
            "A_scale": 1e-6,
            "A_power": 4.0,
            "B_scale": 1.0,
            "B_radius": 60.0,
            "B_thickness": 10.0,
            "B_sld_core": 1.0,
            "B_sld_shell": 2.0,
            "B_sld_solvent": 3.0,
            "B_volfraction": 0.2,
            "B_structure_factor_mode": 1.0,
            "B_radius_effective_mode": 1.0,
            "scale": 1.0,
            "background": 0.001,
        },
    }

    kernel = load_kernel_model(model_name)
    p = standard_defaults.get(model_name, {}).copy()
    if not p:
        for kp in kernel.info.parameters.kernel_parameters + kernel.info.parameters.common_parameters:
            if kp.name not in ("theta", "phi", "psi"):
                p[kp.name] = float(kp.default)
    if params:
        p.update(params)

    dummy_data = SasmodelsData1D(x=q, y=np.ones_like(q), dy=np.ones_like(q))
    calculator = DirectModel(dummy_data, kernel)
    i_true = calculator(**p)

    rng = np.random.default_rng(seed)
    dy = np.maximum(i_true * noise_level, 1e-8)
    i_noisy = i_true + rng.normal(0.0, dy)
    i_noisy = np.maximum(i_noisy, 1e-10)

    data = SasmodelsData1D(x=q, y=i_noisy, dy=dy)
    return data, p


def _eval_chunk_worker(args: Tuple) -> np.ndarray:
    """
    Worker function for chunked multiprocessing of parameter evaluations.
    Top-level function required for Windows process pickling.
    """
    model_name, x, y, dy, dx, param_names, param_chunk, base_params, normalized = args
    data = SasmodelsData1D(x=x, y=y, dy=dy, dx=dx)
    kernel = load_kernel_model(model_name)
    calculator = DirectModel(data, kernel)

    n_pts = len(param_chunk)
    chi2_arr = np.empty(n_pts, dtype=np.float64)
    inv_dy_sq = 1.0 / (dy**2)
    n_data = len(x) if normalized else 1.0

    current_params = base_params.copy()
    for i in range(n_pts):
        for name, val in zip(param_names, param_chunk[i]):
            current_params[name] = float(val)
        try:
            i_theory = calculator(**current_params)
            diff = i_theory - y
            chi2_arr[i] = np.dot(diff * diff, inv_dy_sq) / n_data
        except Exception:
            chi2_arr[i] = 1e12

    return chi2_arr


class ModelEvaluator:
    """
    Fast χ² evaluation engine for arbitrary sasmodels models.
    Supports single, batch, and parallel execution.
    """

    def __init__(
        self,
        model_name: str,
        data: Optional[Any] = None,
        default_params: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize evaluator.

        Args:
            model_name: Name of sasmodels model (e.g. 'sphere', 'cylinder', etc.)
            data: Experimental dataset (prepared via prepare_sas_data or raw).
            default_params: Optional custom default parameter values.
        """
        self.model_name = model_name
        self.model = load_kernel_model(model_name)

        if data is None:
            self.data, gen_p = generate_synthetic_data(model_name)
            default_p = gen_p
        else:
            self.data = prepare_sas_data(data)
            default_p = {}

        self.calculator = DirectModel(self.data, self.model)

        # Extract model parameters metadata
        self.param_info: Dict[str, Any] = {}
        self.param_bounds: Dict[str, Tuple[float, float]] = {}
        self.default_params: Dict[str, float] = {}

        for p in self.model.info.parameters.kernel_parameters:
            if p.name in ("B_radius_effective", "radius_effective"):
                continue
            self.param_info[p.name] = p
            low = p.limits[0] if (p.limits and np.isfinite(p.limits[0])) else 0.0
            high = p.limits[1] if (p.limits and np.isfinite(p.limits[1])) else 1e6
            self.param_bounds[p.name] = (low, high)
            self.default_params[p.name] = float(p.default)

        for p in self.model.info.parameters.common_parameters:
            if p.name in ("B_radius_effective", "radius_effective"):
                continue
            self.param_info[p.name] = p
            low = p.limits[0] if (p.limits and np.isfinite(p.limits[0])) else 0.0
            high = p.limits[1] if (p.limits and np.isfinite(p.limits[1])) else 1e6
            self.param_bounds[p.name] = (low, high)
            self.default_params[p.name] = float(p.default)

        self.default_params.update(default_p)
        if default_params:
            self.default_params.update(default_params)

        for re_p in ("B_radius_effective", "radius_effective"):
            self.default_params.pop(re_p, None)
            self.param_info.pop(re_p, None)
            self.param_bounds.pop(re_p, None)

        # Fix discrete mode parameters to 1.0 (non-fittable calculation modes)
        for mode_p in (
            "B_structure_factor_mode",
            "B_radius_effective_mode",
            "structure_factor_mode",
            "radius_effective_mode",
        ):
            if mode_p in self.default_params:
                self.default_params[mode_p] = 1.0

        self._inv_dy_sq = 1.0 / (self.data.dy ** 2)
        self._n_data = len(self.data.x)

    def get_fitable_1d_parameters(self) -> List[str]:
        """
        Return all available parameters for 1D scattering curve evaluation,
        excluding 2D-only orientation angles, non-fittable discrete calculation modes,
        and internally computed parameters (e.g. radius_effective).
        """
        non_fitable = {
            "B_structure_factor_mode",
            "B_radius_effective_mode",
            "structure_factor_mode",
            "radius_effective_mode",
            "B_radius_effective",
            "radius_effective",
        }
        params = []
        for p in self.model.info.parameters.kernel_parameters:
            if (
                p.name not in non_fitable
                and getattr(p, "type", None) != "orientation"
                and not p.name.endswith("_mode")
            ):
                params.append(p.name)
        for p in self.model.info.parameters.common_parameters:
            if (
                p.name not in params
                and p.name not in non_fitable
                and not p.name.endswith("_mode")
            ):
                params.append(p.name)
        return params

    def get_suggested_bounds(self, param_name: str) -> Tuple[float, float]:
        """
        Return sensible suggested physical exploration bounds (lower, upper) for a parameter.
        """
        raw_b = self.param_bounds.get(param_name, (0.0, 1e6))
        val = abs(self.default_params.get(param_name, 1.0))
        p = param_name.lower()
        if "radius" in p or "length" in p or "thickness" in p:
            low = max(raw_b[0], 1.0)
            high = min(raw_b[1], 1000.0) if raw_b[1] < 1e5 else 1000.0
        elif "sld" in p:
            low = max(raw_b[0], -5.0)
            high = min(raw_b[1], 20.0)
        elif "scale" in p:
            min_scale = 1e-8 if (val > 0 and val < 1e-4) else 1e-4
            low = max(raw_b[0], min_scale)
            high = min(raw_b[1], 1000.0)
        elif "background" in p:
            low = max(raw_b[0], 0.0)
            high = min(raw_b[1], 10.0)
        elif "power" in p:
            low = max(raw_b[0], 0.0)
            high = min(raw_b[1], 10.0)
        elif "volfraction" in p:
            low = max(raw_b[0], 1e-4)
            high = min(raw_b[1], 0.74)
        elif "charge" in p:
            low = max(raw_b[0], 1e-4)
            high = min(raw_b[1], 200.0)
        elif "temperature" in p:
            low = max(raw_b[0], 100.0)
            high = min(raw_b[1], 450.0)
        elif "dielectconst" in p:
            low = max(raw_b[0], 1.0)
            high = min(raw_b[1], 100.0)
        elif "stickiness" in p:
            low = max(raw_b[0], 0.0)
            high = min(raw_b[1], 1.0)
        elif "perturb" in p:
            low = max(raw_b[0], 0.01)
            high = min(raw_b[1], 0.1)
        else:
            low = max(raw_b[0], 1e-4 if val > 0 else -100.0)
            high = min(raw_b[1], max(val * 100.0, 100.0))
        return (float(low), float(high))

    def evaluate(self, params: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        Evaluate theoretical intensity I(q) for given parameters.
        """
        p = self.default_params.copy()
        if params:
            p.update(params)
        return self.calculator(**p)

    def residuals(self, params: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        Calculate weighted residuals: (I_theory - I_exp) / dy
        """
        i_theory = self.evaluate(params)
        return (i_theory - self.data.y) / self.data.dy

    def chi2(
        self,
        params: Optional[Dict[str, float]] = None,
        normalized: bool = True,
    ) -> float:
        """
        Compute χ² for given parameters.

        Args:
            params: Parameter values.
            normalized: If True, returns reduced χ² (divided by N points).
        """
        res = self.residuals(params)
        val = float(np.dot(res, res))
        return val / self._n_data if normalized else val

    def evaluate_batch(
        self,
        param_sets: Union[np.ndarray, List[Dict[str, float]]],
        param_names: Optional[List[str]] = None,
        n_jobs: int = 1,
        chunk_size: int = 2500,
        normalized: bool = True,
    ) -> np.ndarray:
        """
        Evaluate χ² for a batch of parameter sets (up to 100,000+ points).

        Args:
            param_sets: 2D array (N_samples, N_params) or list of param dicts.
            param_names: List of parameter names corresponding to array columns.
            n_jobs: Number of parallel worker processes (1 = fast in-thread loop).
            chunk_size: Chunk size for multiprocessing work distribution.
            normalized: Whether to return reduced χ².

        Returns:
            1D array of χ² values of length N_samples.
        """
        if isinstance(param_sets, list):
            if not param_sets:
                return np.empty(0, dtype=np.float64)
            if isinstance(param_sets[0], dict):
                names = list(param_sets[0].keys())
                matrix = np.array([[row[k] for k in names] for row in param_sets], dtype=np.float64)
                param_names = names
            else:
                matrix = np.asarray(param_sets, dtype=np.float64)
        else:
            matrix = np.asarray(param_sets, dtype=np.float64)

        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)

        n_samples = matrix.shape[0]
        if n_samples == 0:
            return np.empty(0, dtype=np.float64)

        if param_names is None:
            raise ValueError("param_names must be provided when passing a numpy array.")

        # Single process high-speed path
        if n_jobs == 1 or n_samples < 500:
            chi2_arr = np.empty(n_samples, dtype=np.float64)
            current_p = self.default_params.copy()
            y = self.data.y
            inv_dy_sq = self._inv_dy_sq
            denom = float(self._n_data) if normalized else 1.0
            calc = self.calculator

            for i in range(n_samples):
                for name, val in zip(param_names, matrix[i]):
                    current_p[name] = float(val)
                try:
                    i_theory = calc(**current_p)
                    diff = i_theory - y
                    chi2_arr[i] = np.dot(diff * diff, inv_dy_sq) / denom
                except Exception:
                    chi2_arr[i] = 1e12

            return chi2_arr

        # Multiprocessing path
        workers = os.cpu_count() if n_jobs == -1 else n_jobs
        num_chunks = int(np.ceil(n_samples / chunk_size))
        chunks = np.array_split(matrix, num_chunks)

        tasks = [
            (
                self.model_name,
                self.data.x,
                self.data.y,
                self.data.dy,
                getattr(self.data, "dx", None),
                param_names,
                chunk,
                self.default_params,
                normalized,
            )
            for chunk in chunks
        ]

        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_eval_chunk_worker, tasks))

        return np.concatenate(results)
