package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import java.io.File
import java.text.Normalizer
import java.util.Locale
import org.json.JSONObject

/**
 * Pure-Kotlin port of HuggingFace's BERT uncased WordPiece tokenizer (`tokenizer.json`).
 * Matches `BertNormalizer(clean_text=true, handle_chinese_chars=true, strip_accents=true, lowercase=true)`
 * followed by `BertPreTokenizer` and greedy longest-match WordPiece encoding.
 */
internal class BertWordPieceTokenizer private constructor(
    private val vocab: Map<String, Int>,
    private val unkId: Int,
    private val continuingSubwordPrefix: String,
    private val maxInputCharsPerWord: Int,
) {
    fun encode(text: String): IntArray {
        if (text.isBlank()) return IntArray(0)
        val normalized = normalize(text)
        val words = preTokenize(normalized)
        if (words.isEmpty()) return IntArray(0)
        val out = ArrayList<Int>(words.size * 2)
        for (word in words) {
            encodeWord(word, out)
        }
        return IntArray(out.size) { out[it] }
    }

    private fun normalize(text: String): String {
        val cleaned = StringBuilder(text.length)
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            val charCount = Character.charCount(cp)
            i += charCount
            if (cp == 0 || cp == 0xFFFD || isControl(cp)) continue
            if (isWhitespace(cp)) {
                cleaned.append(' ')
            } else if (isChineseChar(cp)) {
                cleaned.append(' ')
                cleaned.appendCodePoint(cp)
                cleaned.append(' ')
            } else {
                cleaned.appendCodePoint(cp)
            }
        }
        val lowered = cleaned.toString().lowercase(Locale.ROOT)
        val decomposed = Normalizer.normalize(lowered, Normalizer.Form.NFD)
        val stripped = StringBuilder(decomposed.length)
        for (ch in decomposed) {
            if (Character.getType(ch) != Character.NON_SPACING_MARK.toInt()) {
                stripped.append(ch)
            }
        }
        return stripped.toString()
    }

    private fun preTokenize(text: String): List<String> {
        val tokens = mutableListOf<String>()
        val current = StringBuilder()
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            val charCount = Character.charCount(cp)
            i += charCount
            when {
                isWhitespace(cp) -> {
                    if (current.isNotEmpty()) {
                        tokens += current.toString()
                        current.clear()
                    }
                }

                isBertPunctuation(cp) -> {
                    if (current.isNotEmpty()) {
                        tokens += current.toString()
                        current.clear()
                    }
                    tokens += String(Character.toChars(cp))
                }

                else -> current.appendCodePoint(cp)
            }
        }
        if (current.isNotEmpty()) {
            tokens += current.toString()
        }
        return tokens
    }

    private fun encodeWord(word: String, out: MutableList<Int>) {
        if (word.length > maxInputCharsPerWord) {
            out.add(unkId)
            return
        }
        var start = 0
        val subIds = ArrayList<Int>(4)
        while (start < word.length) {
            var end = word.length
            var matchedId = -1
            while (start < end) {
                val piece = if (start == 0) {
                    word.substring(start, end)
                } else {
                    continuingSubwordPrefix + word.substring(start, end)
                }
                val id = vocab[piece]
                if (id != null) {
                    matchedId = id
                    break
                }
                end--
            }
            if (matchedId < 0) {
                out.add(unkId)
                return
            }
            subIds.add(matchedId)
            start = end
        }
        out.addAll(subIds)
    }

    companion object {
        fun fromFile(file: File): BertWordPieceTokenizer = fromJson(file.readText(Charsets.UTF_8))

        fun fromJson(json: String): BertWordPieceTokenizer {
            val root = JSONObject(json)
            val model = root.getJSONObject("model")
            val vocabObj = model.getJSONObject("vocab")
            val vocab = HashMap<String, Int>(vocabObj.length() * 2)
            val keys = vocabObj.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                vocab[key] = vocabObj.getInt(key)
            }
            val unkToken = model.optString("unk_token", "[UNK]")
            val unkId = vocab[unkToken] ?: 100
            val prefix = model.optString("continuing_subword_prefix", "##")
            val maxChars = model.optInt("max_input_chars_per_word", 100)
            return BertWordPieceTokenizer(vocab, unkId, prefix, maxChars)
        }

        private fun isWhitespace(cp: Int): Boolean = cp == ' '.code ||
            cp == '\t'.code ||
            cp == '\n'.code ||
            cp == '\r'.code ||
            Character.getType(cp) == Character.SPACE_SEPARATOR.toInt()

        private fun isControl(cp: Int): Boolean {
            if (cp == '\t'.code || cp == '\n'.code || cp == '\r'.code) return false
            val type = Character.getType(cp)
            return type == Character.CONTROL.toInt() || type == Character.FORMAT.toInt()
        }

        private fun isBertPunctuation(cp: Int): Boolean {
            if (cp in 33..47 || cp in 58..64 || cp in 91..96 || cp in 123..126) return true
            val type = Character.getType(cp)
            return type == Character.CONNECTOR_PUNCTUATION.toInt() ||
                type == Character.DASH_PUNCTUATION.toInt() ||
                type == Character.START_PUNCTUATION.toInt() ||
                type == Character.END_PUNCTUATION.toInt() ||
                type == Character.INITIAL_QUOTE_PUNCTUATION.toInt() ||
                type == Character.FINAL_QUOTE_PUNCTUATION.toInt() ||
                type == Character.OTHER_PUNCTUATION.toInt()
        }

        private fun isChineseChar(cp: Int): Boolean = cp in 0x4E00..0x9FFF ||
            cp in 0x3400..0x4DBF ||
            cp in 0x20000..0x2A6DF ||
            cp in 0x2A700..0x2B73F ||
            cp in 0x2B740..0x2B81F ||
            cp in 0x2B820..0x2CEAF ||
            cp in 0xF900..0xFAFF ||
            cp in 0x2F800..0x2FA1F
    }
}
