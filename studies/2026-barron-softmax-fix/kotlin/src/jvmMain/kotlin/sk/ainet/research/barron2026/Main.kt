package sk.ainet.research.barron2026

import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.jvm.LatexTable
import sk.ainet.research.kit.jvm.StudyRunner
import java.nio.file.Path

/**
 * Runs experiments of the study on the JVM. The working directory is the directory of the study.
 * Arguments: the ids of the experiments, or none for all of them.
 */
fun main(args: Array<String>) {
    val study = Path.of("").toAbsolutePath()
    require(study.resolve("STUDY.yaml").toFile().exists()) {
        "Run from the directory of the study (the Gradle task `run` does), not from $study"
    }
    val skainet = System.getProperty("skainet.version") ?: error("The system property skainet.version is not set")

    val written = mutableListOf<ResultRecord>()
    val runner = StudyRunner(study, experiments, versions = mapOf("skainet" to skainet)) { record ->
        Reference.enrich(record).also { written += it }
    }
    val files = runner.run(args)
    files.forEach { println("  wrote ${study.relativize(it)}") }

    val e01 = written.filter { it.experiment == E01WorkedExamples.id }
    if (e01.isNotEmpty()) {
        val table = study.resolve("paper/generated/e01-worked-examples-skainet-$skainet.tex")
        workedExamplesTable(e01).write(table, source = "results/E01/jvm/fp32/records.jsonl (SKaiNET $skainet)")
        println("  wrote ${study.relativize(table)}")
    }
}

/** One row per entry of every case: the measured value beside the reference. */
private fun workedExamplesTable(records: List<ResultRecord>): LatexTable {
    val names = mapOf(
        "log_softmax" to "log-softmax",
        "softmax_first_entry_gradient" to "gradient of softmax, first entry",
        "cross_entropy_loss" to "cross-entropy",
        "cross_entropy_gradient" to "gradient of cross-entropy",
        "soft_target_cross_entropy_gradient_near" to "gradient, student near teacher",
        "soft_target_cross_entropy_gradient_equal" to "gradient, student equal to teacher",
    )
    val table = LatexTable(listOf("Quantity", "Entry", "SKaiNET, FP32", "Reference", "Defect"), alignment = "lrrrl")
    for ((case, name) in names) {
        val record = records.first { it.case == case }
        val measured = record.values.getValue("measured") as FloatArray
        @Suppress("UNCHECKED_CAST")
        val expected = record.values.getValue("expected") as List<Double>
        for (k in measured.indices) {
            table.row(if (k == 0) name else "", k, measured[k], expected[k], if (k == 0) (record.values["defect"] ?: "none") else "")
        }
    }
    return table
}
