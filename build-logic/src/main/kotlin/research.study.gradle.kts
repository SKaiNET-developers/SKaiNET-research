// Convention for the Gradle module of a study (studies/<study>/kotlin).
//
// On top of `research.kmp` it gives a study:
//   - SKaiNET through its BOM, in the version of the catalog or of -PskainetVersion=…;
//   - the task `run`: the experiments on the JVM, written to results/ of the study;
//   - the capture of the records that tests print (`RESULT {…}`), per test task, and the task
//     `collect`, which runs the tests of the other targets and writes their records to results/.

import org.gradle.api.tasks.testing.AbstractTestTask
import org.gradle.api.tasks.testing.TestDescriptor
import org.gradle.api.tasks.testing.TestOutputEvent
import org.gradle.api.tasks.testing.TestOutputListener

plugins {
    id("research.kmp")
}

val study = extensions.create<StudyExtension>("study")

val catalog = extensions.getByType<VersionCatalogsExtension>().named("libs")

// The SKaiNET version this study measures with. It names the result set: results/E01/skainet-<version>/.
val skainetVersion: String = providers.gradleProperty("skainetVersion").orNull
    ?: catalog.findVersion("skainet").get().requiredVersion

kotlin {
    sourceSets {
        commonMain {
            dependencies {
                implementation(project(":common:study-kit"))
                implementation(project.dependencies.platform("sk.ainet:skainet-bom:$skainetVersion"))
                implementation("sk.ainet.core:skainet-lang-core")
                implementation("sk.ainet.core:skainet-compile-core")
                implementation("sk.ainet.core:skainet-compile-dag")
                implementation("sk.ainet.core:skainet-backend-cpu")
            }
        }
        jvmMain {
            dependencies {
                implementation(project(":common:study-kit-jvm"))
                implementation(project(":common:oracle"))
            }
        }
    }
}

// A test of a study prints the records of its target as lines `RESULT {…}`. They are kept per
// test task in build/study-results/<task>.jsonl.
val captured = layout.buildDirectory.dir("study-results")
val marker = "RESULT "

tasks.withType<AbstractTestTask>().configureEach {
    val file = captured.map { it.file("$name.jsonl") }.get().asFile
    outputs.file(file)
    doFirst {
        file.parentFile.mkdirs()
        file.writeText("")
    }
    addTestOutputListener(object : TestOutputListener {
        override fun onOutput(descriptor: TestDescriptor, event: TestOutputEvent) {
            for (line in event.message.lineSequence()) {
                val at = line.indexOf(marker)
                if (at >= 0) file.appendText(line.substring(at + marker.length).trim() + "\n")
            }
        }
    })
}

fun JavaExec.studyMain() {
    group = "study"
    val jvmMain = kotlin.jvm().compilations.getByName("main")
    classpath = files(jvmMain.output.allOutputs, jvmMain.runtimeDependencyFiles)
    mainClass.set(study.mainClass)
    // The directory of the study: the Gradle module is its kotlin/ directory.
    workingDir = projectDir.parentFile
    systemProperty("skainet.version", skainetVersion)
}

// ./gradlew :studies:<study>:run --args="E01"
tasks.register<JavaExec>("run") {
    description = "Runs the experiments of this study on the JVM and writes their results."
    studyMain()
}

// The test tasks of the targets other than the JVM that this machine can run.
val otherTargetTests = setOf("jsNodeTest", "wasmJsNodeTest", "macosArm64Test", "iosSimulatorArm64Test", "linuxX64Test")

// ./gradlew :studies:<study>:collect
tasks.register<JavaExec>("collect") {
    description = "Runs the tests of the other targets and writes the records they print to results/."
    studyMain()
    val tests = tasks.withType<AbstractTestTask>().matching { it.name in otherTargetTests }
    dependsOn(tests)
    args("collect", captured.get().asFile.absolutePath)
    // The records of a run are the measurement: always run the tests again.
    doFirst { }
}
tasks.withType<AbstractTestTask>().matching { it.name in otherTargetTests }.configureEach {
    outputs.upToDateWhen { false }
}
