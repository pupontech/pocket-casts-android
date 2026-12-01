# Fork-specific R8/ProGuard keep rules for local Vosk ASR and ad-skipping components.
# Applied only when building personal/daily-driver with -PforkMinify=true.

# Vosk on-device speech recognition & JNA native bindings
-keep class org.vosk.** { *; }
-keep class com.sun.jna.** { *; }
-keep class * implements com.sun.jna.** { *; }
-keepclassmembers class * extends com.sun.jna.Structure {
    public <fields>;
}
-dontwarn org.vosk.**
-dontwarn com.sun.jna.**
-dontwarn java.awt.**
-dontwarn javax.swing.**

# HiltWorker used for background download ad-skipping scans
-keep class au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipScanWorker { *; }
