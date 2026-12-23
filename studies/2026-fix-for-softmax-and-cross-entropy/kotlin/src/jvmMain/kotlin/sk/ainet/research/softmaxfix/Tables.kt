package sk.ainet.research.softmaxfix

import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.jvm.JsonReader
import sk.ainet.research.kit.jvm.LatexTable
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.isDirectory
import kotlin.io.path.listDirectoryEntries
import kotlin.io.path.name

/**
 * The tables of a paper of the study, written from the result files of one result set. They are
 * made from what is on disk, so a table holds the records of every target that has been collected.
 *
 * @param paper the directory of the paper under `papers/`; the tables go to its `generated/`
 */
class Tables(private val study: Path, private val resultSet: String, private val paper: String = "reproduction") {

    /** The targets in the order of the tables; a target without results is left out. */
    private val targetOrder = listOf("jvm", "macosArm64", "iosSimulatorArm64", "linuxX64", "wasmJs", "js")

    /** The name of a target in a table. */
    private fun shown(target: String): String = when (target) {
        "jvm" -> "JVM"
        "macosArm64" -> "macOS"
        "iosSimulatorArm64" -> "iOS sim."
        "linuxX64" -> "Linux"
        "wasmJs" -> "Wasm"
        "js" -> "JS"
        else -> target
    }

    /**
     * The compiled-path directories of E04 in this result set, one per processor architecture,
     * keyed by the architecture.
     */
    private fun compiledTargets(): Map<String, Path> {
        val directory = study.resolve("results").resolve(E04CompiledPath.ID).resolve(resultSet)
        if (!directory.isDirectory()) return emptyMap()
        return directory.listDirectoryEntries()
            .filter { it.isDirectory() && it.name.startsWith(E04CompiledPath.TARGET_PREFIX) }
            .sortedBy { it.name }
            .associateBy { it.name.removePrefix(E04CompiledPath.TARGET_PREFIX) }
    }

    private fun records(experiment: String): Map<String, List<ResultRecord>> {
        val directory = study.resolve("results").resolve(experiment).resolve(resultSet)
        if (!directory.isDirectory()) return emptyMap()
        val byTarget = directory.listDirectoryEntries().filter { it.isDirectory() }.associate { target ->
            val file = target.resolve("fp32").resolve("records.jsonl")
            target.name to if (Files.exists(file)) Files.readAllLines(file).filter { it.isNotBlank() }.map(JsonReader::record) else emptyList()
        }
        return targetOrder.filter { !byTarget[it].isNullOrEmpty() }.associateWith { byTarget.getValue(it) }
    }

    fun writeAll(): List<Path> {
        val written = mutableListOf<Path>()
        fun write(name: String, source: String, table: LatexTable?) {
            if (table == null) return
            val file = study.resolve("papers/$paper/generated/$name-$resultSet.tex")
            table.write(file, source = "$source ($resultSet)")
            written.add(file)
        }
        write("e01-worked-examples", "results/E01/$resultSet/jvm/fp32/records.jsonl", workedExamples())
        write("e01-targets", "results/E01/$resultSet/*/fp32/records.jsonl", workedExamplesByTarget())
        write("e02-cliffs", "results/E02/$resultSet/*/fp32/records.jsonl", cliffs())
        write("e03-edge-cases", "results/E03/$resultSet/*/fp32/records.jsonl", edgeCases())
        write("e05-loss-variants", "results/E05/$resultSet/*/fp32/records.jsonl", lossVariants())
        write("e04-compiled", "results/E04/$resultSet/${E04CompiledPath.TARGET_PREFIX}*/*/records.jsonl", compiled())
        write("e14-compiler", "results/E14/$resultSet/c-*/fp32/records.jsonl", compiler())
        write("e13-logit-size", "results/E13/$resultSet/*/fp32/records.jsonl and results/E04 (compiled)", logitSize())
        return written
    }

    private fun numbers(record: ResultRecord, name: String): List<Double> =
        (record.values.getValue(name) as List<*>).map { (it as? Number)?.toDouble() ?: (it as String).toDouble() }

    /** One row per entry of every case on the JVM: the measured value beside the reference. */
    private fun workedExamples(): LatexTable? {
        val records = records(E01WorkedExamples.id)["jvm"] ?: return null
        val names = linkedMapOf(
            "log_softmax" to "log-softmax",
            "softmax_first_entry_gradient" to "gradient of softmax, first entry",
            "cross_entropy_loss" to "cross-entropy",
            "cross_entropy_gradient" to "gradient of cross-entropy",
            "soft_target_cross_entropy_gradient_near" to "gradient, student near teacher",
            "soft_target_cross_entropy_gradient_equal" to "gradient, student equal to teacher",
            "distillation_loss_near" to "distillation, student near teacher",
            "distillation_gradient_near" to "gradient of distillation, near",
            "distillation_loss_equal" to "distillation, student equal to teacher",
            "distillation_gradient_equal" to "gradient of distillation, equal",
        )
        val table = LatexTable(listOf("Quantity", "Entry", "SKaiNET, FP32", "Reference", "Defect"), alignment = "lrrrl")
        for ((case, name) in names) {
            // DistillationLoss is in SKaiNET 0.68.0 and later; the records of 0.67.0 have no such case.
            val record = records.firstOrNull { it.case == case } ?: continue
            val measured = Reference.floats(record, "measured")
            val expected = numbers(record, "expected")
            for (k in measured.indices) {
                table.row(if (k == 0) name else "", k, measured[k], expected[k], if (k == 0) (record.values["defect"] ?: "none") else "")
            }
        }
        return table
    }

    /** The entry of the dominating logit of the first worked example, per target. */
    private fun workedExamplesByTarget(): LatexTable? {
        val byTarget = records(E01WorkedExamples.id)
        if (byTarget.isEmpty()) return null
        val cases = linkedMapOf(
            "log_softmax" to "log-softmax",
            "cross_entropy_loss" to "cross-entropy",
            "cross_entropy_gradient" to "gradient of cross-entropy",
            "softmax_first_entry_gradient" to "gradient of softmax",
        )
        val table = LatexTable(listOf("Quantity") + byTarget.keys.map(::shown) + "Reference", alignment = "l" + "r".repeat(byTarget.size + 1))
        for ((case, name) in cases) {
            val perTarget = byTarget.values.map { records -> Reference.floats(records.first { it.case == case }, "measured")[0] }
            val reference = numbers(byTarget.values.first().first { it.case == case }, "expected")[0]
            table.row(name, *perTarget.toTypedArray(), reference)
        }
        return table
    }

    /** Where each quantity of the sweep is lost, per target. */
    private fun cliffs(): LatexTable? {
        val byTarget = records(E02MarginSweep.id)
        if (byTarget.isEmpty()) return null
        val rows = listOf(
            Triple("log-softmax, largest entry", "log_softmax_largest_entry", ""),
            Triple("gradient of cross-entropy, target", "cross_entropy_gradient", "AtTarget"),
            Triple("gradient of softmax, largest entry", "softmax_gradient", "AtTarget"),
        )
        val table = LatexTable(
            listOf("Quantity", "Target", "Exactly zero from", "Inaccurate from", "Zero is right from"), alignment = "llrrr",
        )
        for ((name, case, suffix) in rows) {
            var firstRow = true
            for ((target, records) in byTarget) {
                val record = records.first { it.case == case }
                fun margin(field: String): Any? = (record.values[field + suffix] as? Number)?.toDouble()
                table.row(if (firstRow) name else "", shown(target), margin("collapseMargin"), margin("firstInaccurateMargin"), margin("underflowMargin"))
                firstRow = false
            }
        }
        return table
    }

    /**
     * Where each loss variant loses its value and its gradient at the target. Targets with the
     * same margins share a row.
     */
    private fun lossVariants(): LatexTable? {
        val byTarget = records(E05LossVariants.id)
        if (byTarget.isEmpty()) return null
        val table = LatexTable(
            listOf("Variant", "Quantity", "Targets", "Exactly zero from", "Inaccurate from", "Zero is right from"), alignment = "lllrrr",
        )
        val quantities = listOf(Triple("loss", "loss", ""), Triple("gradient", "gradient at the target", "AtTarget"))
        for (variant in LossVariant.all) {
            var firstRow = true
            for ((quantity, name, suffix) in quantities) {
                val case = "${variant.id}_$quantity"
                val margins = byTarget.mapValues { (_, records) ->
                    val record = records.first { it.case == case }
                    listOf("collapseMargin", "firstInaccurateMargin", "underflowMargin").map { (record.values[it + suffix] as? Number)?.toDouble() }
                }
                for ((values, targets) in margins.entries.groupBy({ it.value }, { it.key })) {
                    table.row(if (firstRow) variant.title else "", name, targets.joinToString(", ", transform = ::shown), *values.toTypedArray())
                    firstRow = false
                }
            }
        }
        return table
    }

    /**
     * The margin from which log-softmax is exactly zero, per offset on the logits: the CPU backend
     * on each target, and the compiled module.
     */
    private fun logitSize(): LatexTable? {
        val byTarget = records(E13LogitSize.id).mapValues { (_, records) -> records.first { it.case == "log_softmax_largest_entry" } }.toMutableMap()
        val compiled = compiledTargets().mapNotNull { (architecture, directory) ->
            val file = directory.resolve("fp32").resolve("records.jsonl")
            if (!Files.exists(file)) return@mapNotNull null
            Files.readAllLines(file).filter { it.isNotBlank() }.map(JsonReader::record)
                .firstOrNull { it.case == "log_softmax_largest_entry_by_logit_size" }?.let { architecture to it }
        }
        if (byTarget.isEmpty()) return null
        // Targets with the same margins share a column.
        fun margins(record: ResultRecord): List<Double?> = (record.values.getValue("collapseMargins") as List<*>).map { (it as? Number)?.toDouble() }
        val columns = byTarget.entries.groupBy({ margins(it.value) }, { it.key }).map { (values, targets) -> targets.joinToString(", ", transform = ::shown) to values }.toMutableList()
        for ((architecture, record) in compiled) columns += (if (compiled.size == 1) "IREE" else "IREE, $architecture") to margins(record)
        val offsets = (byTarget.values.first().values.getValue("offsetValues") as List<*>).map { (it as Number).toDouble() }
        val largest = (byTarget.values.first().values.getValue("largestMargin") as Number).toDouble()
        val table = LatexTable(listOf("Offset") + columns.map { it.first }, alignment = "r" + "r".repeat(columns.size))
        for ((i, offset) in offsets.withIndex()) {
            val cells = columns.map { (_, values) -> values[i] ?: LatexTable.Tex("$> " + LatexTable.number(largest).trim('$') + "$") }
            table.row(offset, *cells.toTypedArray())
        }
        return table
    }

    /**
     * The margin from which each form in C is exactly zero, per set of compiler options. One block
     * of rows per compiler that has results; a form that is never zero in the sweep has a dash.
     */
    private fun compiler(): LatexTable? {
        val directory = study.resolve("results").resolve(E14Compiler.ID).resolve(resultSet)
        if (!directory.isDirectory()) return null
        val byCompiler = directory.listDirectoryEntries().filter { it.isDirectory() }.sortedBy { it.name }.associate { target ->
            val file = target.resolve("fp32").resolve("records.jsonl")
            target.name to if (Files.exists(file)) Files.readAllLines(file).filter { it.isNotBlank() }.map(JsonReader::record) else emptyList()
        }.filterValues { it.isNotEmpty() }
        if (byCompiler.isEmpty()) return null
        val options = byCompiler.values.first().map { it.values.getValue("options") as String }.distinct()
        val forms = linkedMapOf(
            "standard_add_first" to "standard, adds the maximum first",
            "standard_shift_first" to "standard, subtracts the maximum first",
            "fixed" to "fixed",
            "fixed_largest_stored" to "fixed, largest entry stored",
        )
        fun short(option: String) = when {
            "-ffast-math" in option -> "fast-math"
            "-fassociative-math" in option -> "regrouping"
            else -> option
        }
        val table = LatexTable(listOf("Compiler", "Form") + options.map(::short), alignment = "ll" + "r".repeat(options.size))
        for ((target, records) in byCompiler) {
            var firstRow = true
            for ((form, name) in forms) {
                val cells = options.map { option ->
                    val record = records.first { it.values["form"] == form && it.values["options"] == option }
                    (record.values["collapseMargin"] as? Number)?.toDouble()
                }
                table.row(if (firstRow) target.removePrefix("c-") else "", name, *cells.toTypedArray())
                firstRow = false
            }
        }
        return table
    }

    /**
     * Where log-softmax is lost on the compiled path, per processor architecture and float type. A
     * module the compiler refused is a row of its own.
     */
    private fun compiled(): LatexTable? {
        val targets = compiledTargets()
        if (targets.isEmpty()) return null
        val table = LatexTable(listOf("Processor", "Float type", "Exactly zero from", "Inaccurate from", "Zero is right from"), alignment = "llrrr")
        for ((architecture, directory) in targets) {
            var firstRow = true
            for (floatType in listOf("bf16", "fp16", "fp32")) {
                val file = directory.resolve(floatType).resolve("records.jsonl")
                if (!Files.exists(file)) continue
                val record = Files.readAllLines(file).filter { it.isNotBlank() }.map(JsonReader::record).first { it.case == "log_softmax_largest_entry" }
                val processor = if (firstRow) LatexTable.Tex("\\code{${architecture.replace("_", "\\_")}}") else ""
                firstRow = false
                if (record.values.containsKey("compilerErrors")) {
                    table.row(processor, floatType, "does not compile", "", "")
                    continue
                }
                fun margin(field: String): Any? = (record.values[field] as? Number)?.toDouble()
                table.row(processor, floatType, margin("collapseMargin"), margin("firstInaccurateMargin"), margin("underflowMargin"))
            }
        }
        return table
    }

    /** The edge cases: per input and quantity, the defect on each target. */
    private fun edgeCases(): LatexTable? {
        val byTarget = records(E03EdgeCases.id)
        if (byTarget.isEmpty()) return null
        val inputs = linkedMapOf(
            "two_equal_largest" to "$(5, 5, -20)$, target 0",
            "two_equal_largest_dominating" to "$(12, 12, -12)$, target 1",
            "all_but_one_minus_infinity" to "$(0, -\\infty, -\\infty)$, target 0",
            "one_minus_infinity" to "$(3, 1, -\\infty)$, target 0",
            "one_minus_infinity_target_is_smaller" to "$(3, 1, -\\infty)$, target 1",
            "classes_on_dimension_0" to "$(9, -9, -9)$ along dimension 0",
        )
        val quantities = linkedMapOf("log_softmax_" to "log-softmax", "cross_entropy_loss_" to "loss", "cross_entropy_gradient_" to "gradient")
        val table = LatexTable(listOf("Logits", "Quantity") + byTarget.keys.map(::shown), alignment = "ll" + "l".repeat(byTarget.size))
        for ((key, input) in inputs) {
            var firstRow = true
            for ((prefix, quantity) in quantities) {
                val case = prefix + key
                if (byTarget.values.first().none { it.case == case }) continue
                val labels = byTarget.values.map { records -> records.first { it.case == case }.values["defect"] ?: "none" }
                table.row(if (firstRow) LatexTable.Tex(input) else "", quantity, *labels.toTypedArray())
                firstRow = false
            }
        }
        return table
    }
}
