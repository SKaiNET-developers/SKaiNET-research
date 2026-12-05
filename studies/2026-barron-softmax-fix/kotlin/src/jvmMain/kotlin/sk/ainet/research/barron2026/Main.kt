package sk.ainet.research.barron2026

import sk.ainet.research.kit.jvm.JsonReader
import sk.ainet.research.kit.jvm.ResultWriter
import sk.ainet.research.kit.jvm.StudyRunner
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.listDirectoryEntries
import kotlin.io.path.name

/**
 * The working directory is the directory of the study.
 *
 * - `E01 E02 …` or no argument: runs those experiments, or all of them, on the JVM.
 * - `collect <directory>`: reads the records that the tests of the other targets printed
 *   (`<directory>/<test task>.jsonl`), adds the reference, and writes them to `results/`.
 *
 * Both write the tables of the paper `papers/reproduction` again, from everything that is in `results/`.
 */
fun main(args: Array<String>) {
    val study = Path.of("").toAbsolutePath()
    require(Files.exists(study.resolve("STUDY.yaml"))) {
        "Run from the directory of the study (the Gradle tasks `run` and `collect` do), not from $study"
    }
    val skainet = System.getProperty("skainet.version") ?: error("The system property skainet.version is not set")
    val resultSet = "skainet-$skainet"
    val writer = ResultWriter(study, resultSet, versions = mapOf("skainet" to skainet))

    val written = if (args.firstOrNull() == "collect") {
        val directory = Path.of(args.getOrNull(1) ?: error("collect needs the directory of the captured records"))
        // The JVM records come from `run`, with the environment of this process.
        val files = directory.listDirectoryEntries("*.jsonl").filter { it.name != "jvmTest.jsonl" }.sorted()
        val records = files.flatMap { file -> Files.readAllLines(file).filter { it.isNotBlank() }.map(JsonReader::record) }
        require(records.isNotEmpty()) { "No record in $directory: did the tests of the other targets run?" }
        println("collected ${records.size} record(s) of the targets ${records.map { it.target }.distinct()}")
        writer.write(records.map(Reference::enrich))
    } else {
        StudyRunner(writer, experiments, Reference::enrich).run(args.toList())
    }
    (written + Tables(study, resultSet).writeAll()).forEach { println("  wrote ${study.relativize(it)}") }
}
