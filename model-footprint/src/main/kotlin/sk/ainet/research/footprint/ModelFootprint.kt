@file:OptIn(ExperimentalMemoryApi::class)

package sk.ainet.research.footprint

import kotlinx.cli.ArgParser
import kotlinx.cli.ArgType
import kotlinx.cli.default
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.gguf.StreamingGGUFReader
import sk.ainet.io.gguf.planInput
import sk.ainet.io.model.ModelFormat
import sk.ainet.io.onnx.StreamingOnnxReader
import sk.ainet.io.safetensors.StreamingSafeTensorsReader
import sk.ainet.lang.memory.ExperimentalMemoryApi
import sk.ainet.lang.memory.plan.Budget
import sk.ainet.lang.memory.plan.KvCacheMode
import sk.ainet.lang.memory.plan.MemoryPlan
import sk.ainet.lang.memory.plan.MemoryPlans
import sk.ainet.lang.memory.plan.PlanInput
import sk.ainet.lang.memory.plan.KernelCapabilities
import sk.ainet.lang.memory.plan.PlannerProfile
import sk.ainet.lang.memory.plan.resolveWeightForms
import sk.ainet.lang.memory.plan.ProfiledPlan
import java.io.File
import java.io.PrintStream
import kotlin.system.exitProcess
import sk.ainet.io.onnx.planInput as onnxPlanInput
import sk.ainet.io.safetensors.planInput as safeTensorsPlanInput

/**
 * `skainet plan <model> [--ctx N] [--budget 2.1G] [--kv bf16|turboquant] [--profile P] [--list <glob>]`
 *
 * Milestone M0 of SKEEP-003 ("know before you load"), extended to three formats (#1169): prints
 * the memory plan of a **GGUF, safetensors or ONNX** model — weights (resident), and for GGUF
 * also KV cache and forward slab at a context length — against a budget, with concrete
 * suggestions when it does not fit, and lists tensors by `TensorId`. Reads headers/metadata only;
 * no tensor bytes are touched, so a multi-GB file is answered in seconds.
 *
 * safetensors and ONNX carry no architecture metadata, so their plans are weights-only (KV cache
 * and forward slab are not modelled) and the output says so.
 *
 * `--profile` (M2-F6, #1039) plans under a device profile instead of raw defaults: `mobile` is
 * the 2 GB phone (700 MB reserved, weights mapped, KV quantized automatically once the plan
 * passes 80 % of the budget), `desktop` keeps today's behaviour, `native` reserves the smaller
 * Kotlin/Native amount, and `edge` (#1169) is an embedded device with limited memory and
 * compute where `--budget` names the *usable* RAM directly — nothing is subtracted:
 *
 * ```
 * skainet-plan model.onnx --profile edge --budget 2.1G
 * ```
 */
public fun main(args: Array<String>) {
    exitProcess(runPlan(args, System.out, System.err))
}

/** The whole CLI behind a testable seam: parses [args], prints to [out]/[err], returns the exit code. */
internal fun runPlan(args: Array<String>, out: PrintStream, err: PrintStream): Int {
    val parser = ArgParser("model-footprint")
    val model by parser.argument(ArgType.String, fullName = "model", description = "Path to the model file (.gguf, .safetensors, .onnx)")
    val ctx by parser.option(ArgType.Int, fullName = "ctx", description = "Context length to plan for (GGUF only; default: the model's trained context length, or 2048)")
    val budget by parser.option(ArgType.String, fullName = "budget", description = "Memory budget, e.g. 2.1G, 900M, 1500000000; default: JVM max heap + direct memory estimate")
    val kv by parser.option(ArgType.Choice(listOf("bf16", "turboquant"), { it }), fullName = "kv", description = "KV cache mode (GGUF only)").default("bf16")
    val prefill by parser.option(ArgType.Int, fullName = "prefill-chunk", description = "Prefill chunk size for the forward slab (GGUF only)").default(PlanInput.DEFAULT_PREFILL_CHUNK)
    val list by parser.option(ArgType.String, fullName = "list", description = "List tensors whose TensorId matches this glob, e.g. 'model.layers[3].*'")
    val noBudget by parser.option(ArgType.Boolean, fullName = "no-budget", description = "Print the plan without a fit check").default(false)
    val profileName by parser.option(
        ArgType.Choice(listOf("none", "mobile", "desktop", "native", "edge"), { it }),
        fullName = "profile",
        description = "Device profile whose rules the plan follows (M2-F6): mobile = 2 GB phone, " +
            "desktop, native, edge = embedded device where --budget names usable RAM directly",
    ).default("none")
    val kernels by parser.option(
        ArgType.Choice(listOf("all", "dense"), { it }),
        fullName = "kernels",
        description = "What the target's kernels can feed (#1116): all = packed kernels for every " +
            "shipped encoding (the default, and what SKaiNET's CPU backend carries); dense = FP32 " +
            "only, so the plan prices dequantizing every quantized weight at load",
    ).default("all")
    parser.parse(args)

    val file = File(model)
    if (!file.isFile) { err.println("model-footprint: file not found: $model"); return 2 }
    val format = ModelFormat.fromFilePath(model)
    if (format == null) {
        err.println("model-footprint: unrecognized model format (expected .gguf, .safetensors or .onnx): $model")
        return 2
    }

    val kvMode = if (kv == "turboquant") KvCacheMode.TURBOQUANT_4 else KvCacheMode.BF16
    val profile = profileFor(profileName)
    val profiled: ProfiledPlan = JvmRandomAccessSource.open(file).use { src ->
        val stored: PlanInput = when (format) {
            ModelFormat.GGUF ->
                StreamingGGUFReader.open(src).planInput(ctx = ctx, prefillChunk = prefill, kvMode = kvMode)
            ModelFormat.SAFETENSORS ->
                StreamingSafeTensorsReader.open(src).safeTensorsPlanInput(modelName = file.name, ctx = ctx ?: 1)
            ModelFormat.ONNX ->
                StreamingOnnxReader.open(src).onnxPlanInput(modelName = file.name, ctx = ctx ?: 1)
        }
        // Which encodings the *target* can feed is not a property of this machine, so it is asked
        // for rather than detected. `all` keeps the plan exactly as it was before #1116. Dense
        // formats (safetensors/ONNX) resolve to pass-through forms, so this is GGUF-relevant.
        val input = when {
            profile == null -> stored
            else -> try {
                stored.resolveWeightForms(
                    profile,
                    if (kernels == "dense") KernelCapabilities.DENSE_ONLY else KernelCapabilities.EVERYTHING,
                )
            } catch (e: IllegalStateException) {
                // A strict profile refuses a weight nothing on the target can feed. That is an
                // answer to the question the planner was asked, not a crash, so it reads as one.
                err.println("model-footprint: ${e.message}")
                return 1
            }
        }
        val available = budget?.let { parseBytes(it) } ?: Runtime.getRuntime().maxMemory()
        if (profile != null) {
            // A profile owns the reserve, so --budget names what the *device* has, not what the
            // plan may use; without a profile the flag keeps its original meaning. (`edge` sets
            // its reserve to zero, so there the two meanings deliberately coincide.)
            profile.plan(input, available)
        } else {
            val b = when {
                noBudget -> null
                budget != null -> Budget.of(available)
                else -> Budget.available(available)
            }
            ProfiledPlan(PlannerProfile("none", reserveBytes = 0), MemoryPlans.plan(input, b), emptyList())
        }
    }
    if (profiled.plan.input.geometry == null) {
        out.println("weights only — $format carries no architecture metadata, so the KV cache and forward slab are not modelled")
    }
    out.print(if (profile != null) profiled.render() else profiled.plan.render())
    list?.let { glob -> out.print(renderList(profiled.plan, glob)) }
    return if (profiled.plan.fits == false) 1 else 0
}

/** The profile behind a `--profile` value; `null` for "none" (the plan's own defaults). */
internal fun profileFor(name: String): PlannerProfile? = when (name) {
    "mobile" -> PlannerProfile.MOBILE_2GB
    "desktop" -> PlannerProfile.DESKTOP
    "native" -> PlannerProfile.NATIVE
    "edge" -> PlannerProfile.EDGE
    else -> null
}

/** `1.3G`, `900M`, `64K`, `123456` → bytes (decimal suffixes are binary multiples, as the plan prints them). */
internal fun parseBytes(text: String): Long {
    val t = text.trim().uppercase().removeSuffix("B")
    val mult = when (t.lastOrNull()) { 'G' -> 1L shl 30; 'M' -> 1L shl 20; 'K' -> 1L shl 10; else -> 1L }
    val num = if (mult == 1L) t else t.dropLast(1)
    val value = num.toDoubleOrNull() ?: throw IllegalArgumentException("Not a size: '$text' (use e.g. 1.3G, 900M)")
    return (value * mult).toLong()
}

/** `model.layers[3].*` → regex; `*` matches anything, `?` one char, everything else literally. */
internal fun globToRegex(glob: String): Regex =
    Regex("^" + glob.split('*').joinToString(".*") { part -> part.split('?').joinToString(".") { Regex.escape(it) } } + "$")

internal fun renderList(plan: MemoryPlan, glob: String): String = buildString {
    val re = globToRegex(glob)
    val rows = plan.input.weights.filter { w -> (w.id?.canonical ?: w.name).let { re.matches(it) } }
    append('\n'); append("tensors matching '").append(glob).append("': ").append(rows.size).append('\n')
    val idWidth = (rows.maxOfOrNull { (it.id?.canonical ?: "—").length } ?: 10).coerceAtMost(60)
    for (w in rows) {
        append("  ")
        append((w.id?.canonical ?: "—").padEnd(idWidth)); append("  ")
        append(w.format.toString().padEnd(18))
        append("n=").append(w.elementCount.toString().padEnd(12))
        append(MemoryPlans.formatBytes(w.bytes).padStart(8))
        append("   ← ").append(w.name)
        append('\n')
    }
}
