package sk.ainet.research.STUDYPACKAGE

import sk.ainet.research.kit.jvm.StudyRunner
import java.nio.file.Path

/** Runs experiments of the study on the JVM. The working directory is the directory of the study. */
fun main(args: Array<String>) {
    val study = Path.of("").toAbsolutePath()
    val skainet = System.getProperty("skainet.version") ?: error("The system property skainet.version is not set")
    val runner = StudyRunner(study, experiments, versions = mapOf("skainet" to skainet))
    runner.run(args).forEach { println("  wrote ${study.relativize(it)}") }
}
