package sk.ainet.research.STUDYPACKAGE

import sk.ainet.research.kit.jvm.ResultWriter
import sk.ainet.research.kit.jvm.StudyRunner
import java.nio.file.Path

/** Runs experiments of the study on the JVM. The working directory is the directory of the study. */
fun main(args: Array<String>) {
    val study = Path.of("").toAbsolutePath()
    val skainet = System.getProperty("skainet.version") ?: error("The system property skainet.version is not set")
    val writer = ResultWriter(study, resultSet = "skainet-$skainet", versions = mapOf("skainet" to skainet))
    StudyRunner(writer, experiments).run(args.toList()).forEach { println("  wrote ${study.relativize(it)}") }
}
