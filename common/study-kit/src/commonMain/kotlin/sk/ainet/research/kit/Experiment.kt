package sk.ainet.research.kit

/**
 * An experiment of a study: a pure function from a [RunContext] to result records. It does no
 * input or output, so the same experiment runs on every target; a runner decides where the
 * records go.
 */
public interface Experiment {
    /** A short id that is stable for the life of the study, for example `E01`. */
    public val id: String

    /** What the experiment measures, in one sentence. */
    public val title: String

    /** The figure, table or section of the original paper it corresponds to. */
    public val mapsTo: String

    public fun run(context: RunContext): List<ResultRecord>
}

/**
 * What a runner hands to an experiment.
 *
 * @param target the name written into every record, by default the target the code runs on
 * @param seeds the seeds of a randomised experiment; an experiment without randomness ignores them
 * @param parameters free parameters a runner may override, for example a smaller step count for a
 *   smoke test
 */
public class RunContext(
    public val target: String = currentTarget,
    public val seeds: List<Long> = seeds(count = 5),
    public val parameters: Map<String, String> = emptyMap(),
)

/** [count] seeds, the same on every target and in every run: `base`, `base + 1`, … */
public fun seeds(count: Int, base: Long = 20261205L): List<Long> {
    require(count >= 0) { "A seed count is not negative, got $count" }
    return List(count) { base + it }
}
