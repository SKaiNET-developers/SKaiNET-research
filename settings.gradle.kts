rootProject.name = "SKaiNET-research"

pluginManagement {
    includeBuild("build-logic")
    repositories {
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    // The default mode: the Kotlin plugin adds the Node.js download repositories to the root project.
    repositories {
        mavenCentral()
        // A local SKaiNET build, for development only. A result in a paper comes from a release.
        mavenLocal {
            mavenContent { includeGroupAndSubgroups("sk.ainet") }
        }
    }
}

include(":common:study-kit")
include(":common:study-kit-jvm")
include(":common:oracle")

// A study is the directory studies/<year>-<title of the paper>; its Gradle module is in kotlin/.
fun study(directory: String) {
    val path = ":studies:$directory"
    include(path)
    project(path).projectDir = file("studies/$directory/kotlin")
}

study("2026-fix-for-softmax-and-cross-entropy")
