#include <jni.h>
#include <string>
#include <vector>

#include "asr_engine.h"

namespace {

qwen3asr::AsrEngine & getEngine() {
    static qwen3asr::AsrEngine engine;
    return engine;
}

std::string jstringToUtf8(JNIEnv * env, jstring s) {
    if (!s) return "";
    const jsize len = env->GetStringLength(s);
    if (len == 0) return "";
    const char * utf = env->GetStringUTFChars(s, nullptr);
    if (!utf) return "";
    std::string out(utf);
    env->ReleaseStringUTFChars(s, utf);
    return out;
}

jstring utf8ToJstring(JNIEnv * env, const std::string & s) {
    return env->NewStringUTF(s.c_str());
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_local_qwen3asr_nativebridge_NativeAsrEngine_nativeLoad(
        JNIEnv * env,
        jobject /*thiz*/,
        jstring decoder_path,
        jstring mmproj_path,
        jint threads) {
    const std::string dec = jstringToUtf8(env, decoder_path);
    const std::string mm = jstringToUtf8(env, mmproj_path);
    const auto res = getEngine().load(dec, mm, static_cast<int32_t>(threads));
    return utf8ToJstring(env, qwen3asr::AsrEngine::loadResultToJson(res));
}

JNIEXPORT void JNICALL
Java_com_local_qwen3asr_nativebridge_NativeAsrEngine_nativeUnload(
        JNIEnv * /*env*/,
        jobject /*thiz*/) {
    getEngine().unload();
}

JNIEXPORT jboolean JNICALL
Java_com_local_qwen3asr_nativebridge_NativeAsrEngine_nativeIsLoaded(
        JNIEnv * /*env*/,
        jobject /*thiz*/) {
    return getEngine().isLoaded() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_local_qwen3asr_nativebridge_NativeAsrEngine_nativeSetThreads(
        JNIEnv * /*env*/,
        jobject /*thiz*/,
        jint threads) {
    return getEngine().setThreads(static_cast<int32_t>(threads)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_local_qwen3asr_nativebridge_NativeAsrEngine_nativeCancel(
        JNIEnv * /*env*/,
        jobject /*thiz*/) {
    getEngine().cancel();
}

JNIEXPORT jstring JNICALL
Java_com_local_qwen3asr_nativebridge_NativeAsrEngine_nativeTranscribePcm(
        JNIEnv * env,
        jobject /*thiz*/,
        jfloatArray pcm_array,
        jboolean force_chinese,
        jstring hotwords,
        jint max_tokens) {
    if (!pcm_array) {
        qwen3asr::TranscribeResult err;
        err.error = "Null PCM array";
        return utf8ToJstring(env, qwen3asr::AsrEngine::transcribeResultToJson(err));
    }
    const jsize n = env->GetArrayLength(pcm_array);
    std::vector<float> buf(static_cast<size_t>(std::max(0, n)));
    if (n > 0) {
        env->GetFloatArrayRegion(pcm_array, 0, n, buf.data());
    }
    const std::string hw = jstringToUtf8(env, hotwords);
    const auto res = getEngine().transcribePcm(
        buf.data(), buf.size(),
        force_chinese == JNI_TRUE,
        hw,
        static_cast<int32_t>(max_tokens)
    );
    return utf8ToJstring(env, qwen3asr::AsrEngine::transcribeResultToJson(res));
}

JNIEXPORT jstring JNICALL
Java_com_local_qwen3asr_nativebridge_NativeAsrEngine_nativeTranscribeAudioBytes(
        JNIEnv * env,
        jobject /*thiz*/,
        jbyteArray audio_bytes,
        jboolean force_chinese,
        jstring hotwords,
        jint max_tokens) {
    if (!audio_bytes) {
        qwen3asr::TranscribeResult err;
        err.error = "Null audio bytes";
        return utf8ToJstring(env, qwen3asr::AsrEngine::transcribeResultToJson(err));
    }
    const jsize n = env->GetArrayLength(audio_bytes);
    std::vector<uint8_t> buf(static_cast<size_t>(std::max(0, n)));
    if (n > 0) {
        env->GetByteArrayRegion(audio_bytes, 0, n, reinterpret_cast<jbyte *>(buf.data()));
    }
    const std::string hw = jstringToUtf8(env, hotwords);
    const auto res = getEngine().transcribeAudioBytes(
        buf.data(), buf.size(),
        force_chinese == JNI_TRUE,
        hw,
        static_cast<int32_t>(max_tokens)
    );
    return utf8ToJstring(env, qwen3asr::AsrEngine::transcribeResultToJson(res));
}

} // extern "C"
