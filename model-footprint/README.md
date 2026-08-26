# model-footprint

*Will this model fit on an embedded device with limited memory and compute — before anyone
spends a day converting it?*

A standalone Kotlin/JVM CLI that analyzes **GGUF, safetensors and ONNX** model files from their
headers/metadata only — no tensor payload is ever read, so a multi-gigabyte file is answered in
seconds — and prints a verdict against a usable-RAM budget:

```
./gradlew installDist
build/install/model-footprint/bin/model-footprint model.onnx --profile edge --budget 2.1G
```

Exit code `0` = fits, `1` = does not fit, `2` = bad input — so the check scripts cleanly.

The `edge` profile treats `--budget` as the *usable* RAM directly (nothing is subtracted).
safetensors and ONNX carry no architecture metadata, so their plans are weights-only (the output
says so; KV cache and forward slab are modelled for GGUF, where `--ctx` applies). ONNX weights
kept in a sibling `external_data` file are priced by their declared lengths. File weights are a
lower bound — leave headroom for the runtime's own buffers on top of the verdict.

## Status: waiting for a stable SKaiNET core release

All analysis machinery lives in [SKaiNET core](https://github.com/SKaiNET-developers/SKaiNET)
(`MemoryPlans`, `PlannerProfile.EDGE`, the per-format `planInput` extensions — see
SKaiNET-developers/SKaiNET#1169 and SKaiNET-developers/SKaiNET#1170); this project is only the
CLI over that API. The required APIs are **newer than the published `0.40.1`**, so until the next
stable release ships, build core locally first:

```
# in the SKaiNET core repo, branch with #1170 merged:
./gradlew publishToMavenLocal
# then here:
./gradlew test installDist
```

This branch is parked until that release; see SKaiNET-developers/SKaiNET-research#5 for the idea
and the open research questions (runtime headroom calibration, ONNX quantized conventions,
verdict honesty without geometry metadata).
