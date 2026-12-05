package sk.ainet.research.kit.jvm

import sk.ainet.research.kit.Experiment
import sk.ainet.research.kit.Json
import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.RunContext
import java.nio.file.Files
import java.nio.file.Path

/**
 * Runs experiments of a study on the JVM and writes their records below `results/`:
 *
 * ```
 * results/<experiment>/<target>/<float type>/records.jsonl
 * results/<experiment>/<target>/environment.json
 * ```
 *
 * A file holds nothing that changes between two runs of the same code on the same machine: no
 * time, no duration, no path. Running an experiment again and getting a different file is then
 * a finding, and it shows in the diff.
 *
 * @param studyDirectory the directory of the study, the one that holds `results/`
 * @param experiments every experiment of the study
 * @param versions what the results were measured with, written into `environment.json`
 *   (for example `"skainet" to "0.67.0"`)
 * @param enrich called for every record before it is written, to add what only the JVM can
 *   compute, such as the value of a high-precision reference
 */
public class StudyRunner(
    private val studyDirectory: Path,
    private val experiments: List<Experiment>,
    private val versions: Map<String, String>,
    private val enrich: (ResultRecord) -> ResultRecord = { it },
) {
    init {
        val duplicates = experiments.groupBy { it.id }.filterValues { it.size > 1 }.keys
        require(duplicates.isEmpty()) { "Experiment ids are used twice: $duplicates" }
    }

    /**
     * `args` names the experiments to run, by id; without an argument, or with `all`, every
     * experiment runs. Returns the files that were written.
     */
    public fun run(args: Array<String>, context: RunContext = RunContext()): List<Path> {
        val wanted = args.filter { it != "all" }
        val unknown = wanted.filter { id -> experiments.none { it.id == id } }
        require(unknown.isEmpty()) { "No experiment $unknown; this study has ${experiments.map { it.id }}" }
        val selected = if (wanted.isEmpty()) experiments else experiments.filter { it.id in wanted }

        val written = mutableListOf<Path>()
        for (experiment in selected) {
            val records = experiment.run(context).map(enrich)
            require(records.all { it.experiment == experiment.id }) {
                "${experiment.id} returned a record of another experiment"
            }
            val experimentDirectory = studyDirectory.resolve("results").resolve(experiment.id)
            for ((target, ofTarget) in records.groupBy { it.target }) {
                val targetDirectory = experimentDirectory.resolve(target)
                for ((floatType, group) in ofTarget.groupBy { it.floatType }) {
                    val file = targetDirectory.resolve(floatType).resolve("records.jsonl")
                    Files.createDirectories(file.parent)
                    Files.writeString(file, group.joinToString("\n", postfix = "\n") { it.toJsonLine() })
                    written.add(file)
                }
                val environment = targetDirectory.resolve("environment.json")
                Files.writeString(environment, Json.encode(Environment.describe(versions)) + "\n")
                written.add(environment)
            }
            println("${experiment.id}: ${records.size} record(s) — ${experiment.title}")
        }
        return written
    }
}
