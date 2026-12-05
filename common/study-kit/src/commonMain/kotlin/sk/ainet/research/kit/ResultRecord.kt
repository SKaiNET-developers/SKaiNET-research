package sk.ainet.research.kit

/**
 * One measurement of an experiment: what was measured, where, and the numbers.
 *
 * A result file holds one record per line (JSON lines). The fields that identify a record come
 * first and in a fixed order, so that two result files can be compared as text.
 *
 * @param experiment the id of the experiment, for example `E01`
 * @param case the name of the measurement inside the experiment
 * @param target where the code ran, see [currentTarget]
 * @param floatType the float type of the computation, for example `fp32`
 * @param seed the random seed, or null for a measurement without randomness
 * @param values the measured numbers and their context; lists and maps are allowed
 */
public data class ResultRecord(
    val experiment: String,
    val case: String,
    val target: String,
    val floatType: String,
    val seed: Long? = null,
    val values: Map<String, Any?> = emptyMap(),
) {
    init {
        val reserved = setOf("experiment", "case", "target", "floatType", "seed")
        val clash = values.keys.filter { it in reserved }
        require(clash.isEmpty()) { "A value may not use the name of an identifying field: $clash" }
    }

    /** The record as one line of JSON, without a line break. */
    public fun toJsonLine(): String {
        val fields = LinkedHashMap<String, Any?>()
        fields["experiment"] = experiment
        fields["case"] = case
        fields["target"] = target
        fields["floatType"] = floatType
        fields["seed"] = seed
        fields.putAll(values)
        return Json.encode(fields)
    }
}
