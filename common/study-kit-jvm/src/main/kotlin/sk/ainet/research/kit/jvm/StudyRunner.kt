package sk.ainet.research.kit.jvm

import sk.ainet.research.kit.Experiment
import sk.ainet.research.kit.Json
import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.RunContext
import java.nio.file.Files
import java.nio.file.Path

/**
 * Writes records of a study below `results/`:
 *
 * ```
 * results/<experiment>/<result set>/<target>/<float type>/records.jsonl
 * results/<experiment>/<result set>/<target>/environment.json
 * ```
 *
 * The result set names what the records were measured with, for example `skainet-0.67.0`; a
 * study that compares two versions of a library has one result set for each.
 *
 * A file holds nothing that changes between two runs of the same code on the same machine: no
 * time, no duration, no path. Running an experiment again and getting a different file is then
 * a finding, and it shows in the diff.
 *
 * @param studyDirectory the directory of the study, the one that holds `results/`
 * @param resultSet the directory name of this set of results; letters, digits, `.`, `-`, `_`
 * @param versions what the results were measured with, written into `environment.json`
 */
public class ResultWriter(
    private val studyDirectory: Path,
    private val resultSet: String,
    private val versions: Map<String, String>,
) {
    init {
        require(Regex("[A-Za-z0-9._-]+").matches(resultSet)) { "A result set is a plain directory name, got '$resultSet'" }
    }

    /**
     * Writes [records], replacing the files of every experiment, target and float type they
     * belong to. [environment] says whether `environment.json` is written beside them: the
     * machine that writes is the machine that measured only for records of this process.
     */
    public fun write(records: List<ResultRecord>, environment: Boolean = true): List<Path> {
        val written = mutableListOf<Path>()
        for ((experiment, ofExperiment) in records.groupBy { it.experiment }) {
            val experimentDirectory = studyDirectory.resolve("results").resolve(experiment).resolve(resultSet)
            for ((target, ofTarget) in ofExperiment.groupBy { it.target }) {
                val targetDirectory = experimentDirectory.resolve(target)
                for ((floatType, group) in ofTarget.groupBy { it.floatType }) {
                    val file = targetDirectory.resolve(floatType).resolve("records.jsonl")
                    Files.createDirectories(file.parent)
                    Files.writeString(file, group.joinToString("\n", postfix = "\n") { it.toJsonLine() })
                    written.add(file)
                }
                if (environment) {
                    val file = targetDirectory.resolve("environment.json")
                    Files.writeString(file, Json.encode(Environment.describe(versions)) + "\n")
                    written.add(file)
                }
            }
        }
        return written
    }
}

/**
 * Runs experiments of a study on the JVM and writes their records with a [ResultWriter].
 *
 * @param experiments every experiment of the study
 * @param enrich called for every record before it is written, to add what only the JVM can
 *   compute, such as the value of a high-precision reference
 */
public class StudyRunner(
    private val writer: ResultWriter,
    private val experiments: List<Experiment>,
    private val enrich: (ResultRecord) -> ResultRecord = { it },
) {
    init {
        val duplicates = experiments.groupBy { it.id }.filterValues { it.size > 1 }.keys
        require(duplicates.isEmpty()) { "Experiment ids are used twice: $duplicates" }
    }

    /**
     * `ids` names the experiments to run; when it is empty, or holds `all`, every experiment
     * runs. Returns the files that were written.
     */
    public fun run(ids: List<String>, context: RunContext = RunContext()): List<Path> {
        val wanted = ids.filter { it != "all" }
        val unknown = wanted.filter { id -> experiments.none { it.id == id } }
        require(unknown.isEmpty()) { "No experiment $unknown; this study has ${experiments.map { it.id }}" }
        val selected = if (wanted.isEmpty()) experiments else experiments.filter { it.id in wanted }

        val written = mutableListOf<Path>()
        for (experiment in selected) {
            val records = experiment.run(context).map(enrich)
            require(records.all { it.experiment == experiment.id }) {
                "${experiment.id} returned a record of another experiment"
            }
            written.addAll(writer.write(records))
            println("${experiment.id}: ${records.size} record(s) — ${experiment.title}")
        }
        return written
    }
}
