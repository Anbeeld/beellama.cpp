#!/usr/bin/env python3

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOW_BIT_TYPES = ("Q6_0", "Q6_1", "Q3_0", "Q3_1", "Q2_0S", "Q2_1")
MMQ_TYPES = LOW_BIT_TYPES + ("Q2_0",)


def require(source: str, needle: str, message: str) -> None:
    if needle not in source:
        raise AssertionError(message)


def main() -> None:
    mmq = (ROOT / "ggml/src/ggml-cuda/mmq.cuh").read_text(encoding="utf-8")
    config = (ROOT / "ggml/src/ggml-cuda/mmq-config.cuh").read_text(encoding="utf-8")
    loaders = (ROOT / "ggml/src/ggml-cuda/mmq-load-tiles.cuh").read_text(encoding="utf-8")

    for cache_type in MMQ_TYPES:
        require(
            mmq,
            f"GGML_TYPE_{cache_type}",
            f"CUDA MMQ dispatch/configuration for {cache_type} was lost during an upstream merge",
        )
        require(
            config,
            f"DECL_MMQ_CASE(GGML_TYPE_{cache_type})",
            f"CUDA MMQ template declarations for {cache_type} were lost during an upstream merge",
        )

    vecdot = (ROOT / "ggml/src/ggml-cuda/vecdotq.cuh").read_text(encoding="utf-8")
    if vecdot.count("#define VDR_Q2_0_Q8_1_MMVQ") != 1:
        raise AssertionError("CUDA Q2_0 MMVQ vector ratio must have exactly one definition")

    # MMQ selects the dot product by SRAM layout. Weight and cache blocks
    # use different loaders to produce the same Q8_0 layout.
    dispatch = " ".join(mmq.split())
    for source_type, loader in (
        ("Q2_0", "q2_0<type, J, fallback>"),
        ("Q2_0S", "q2plane<type, J, fallback, 2, false>"),
    ):
        case = f"case GGML_TYPE_{source_type}:"
        if dispatch.count(case) != 1 or f"{case} return ggml_cuda_mmq_load_tiles_{loader};" not in dispatch:
            raise AssertionError(f"CUDA MMQ must dispatch {source_type} to its own tile loader")

    for layout in ("Q8_0", "Q8_1"):
        branch = f"if constexpr (sram_layout == GGML_CUDA_MMQ_SRAM_LAYOUT_{layout})"
        if branch not in mmq or not mmq.split(branch, 1)[1].lstrip(" {\n").startswith(
            f"return ggml_cuda_mmq_vec_dot_{layout.lower()}_q8_1<"
        ):
            raise AssertionError(f"CUDA MMQ {layout} must use its matching dot product")

    for loader in (
        "ggml_cuda_mmq_load_tiles_q6_0",
        "ggml_cuda_mmq_load_tiles_q6_1",
        "ggml_cuda_mmq_load_tiles_q2plane",
    ):
        require(
            loaders,
            loader,
            f"CUDA MMQ low-bit tile loader {loader} was lost during an upstream merge",
        )

    for source_type, upstream_tuning_type in (
        ("Q6_0", "Q5_0"),
        ("Q6_1", "Q5_1"),
        ("Q3_0", "Q5_0"),
        ("Q3_1", "Q5_1"),
        ("Q2_0S", "Q5_0"),
        ("Q2_1", "Q5_1"),
    ):
        require(
            config,
            f"case GGML_TYPE_{source_type}: return GGML_TYPE_{upstream_tuning_type};",
            f"CUDA MMQ {source_type} must reuse the matching upstream {upstream_tuning_type} tuning rows",
        )


if __name__ == "__main__":
    main()
