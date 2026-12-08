package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import java.io.File
import java.text.Normalizer
import java.util.regex.Pattern
import org.json.JSONArray
import org.json.JSONObject

/**
 * ByteLevel BPE tokenizer matching HuggingFace tokenizers for ModernBERT (`tokenizer.json`).
 * Supports NFC normalization, added tokens (including multi-space tokens), GPT-2 pre-tokenization,
 * and cached BPE merges.
 */
internal class ModernBertTokenizer private constructor(
    private val vocab: Map<String, Int>,
    private val merges: Map<Long, Int>,
    private val specialAdded: Map<String, Int>,
    private val specialRegex: Pattern?,
    private val normalizedAdded: Map<String, Int>,
    private val normalizedRegex: Pattern?,
) {
    private val bpeCache = object : LinkedHashMap<String, IntArray>(4096, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, IntArray>?): Boolean {
            return size > MAX_BPE_CACHE_ENTRIES
        }
    }

    internal val bpeCacheSize: Int get() = synchronized(bpeCache) { bpeCache.size }

    fun encode(text: String): IntArray {
        if (text.isEmpty()) return IntArray(0)
        val out = IntList(maxOf(16, text.length / 3))
        splitByAdded(text, specialRegex, specialAdded) { rawPiece, specialId ->
            if (specialId >= 0) {
                out.add(specialId)
            } else {
                val nfc = Normalizer.normalize(rawPiece, Normalizer.Form.NFC)
                splitByAdded(nfc, normalizedRegex, normalizedAdded) { piece, addedId ->
                    if (addedId >= 0) {
                        out.add(addedId)
                    } else {
                        encodeByteLevel(piece, out)
                    }
                }
            }
        }
        return out.toIntArray()
    }

    private inline fun splitByAdded(
        text: String,
        pattern: Pattern?,
        lookup: Map<String, Int>,
        onPart: (String, Int) -> Unit,
    ) {
        if (pattern == null || text.isEmpty()) {
            if (text.isNotEmpty()) onPart(text, -1)
            return
        }
        val matcher = pattern.matcher(text)
        var cursor = 0
        while (matcher.find()) {
            if (matcher.start() > cursor) {
                onPart(text.substring(cursor, matcher.start()), -1)
            }
            val matched = matcher.group()
            onPart(matched, lookup[matched] ?: -1)
            cursor = matcher.end()
        }
        if (cursor < text.length) {
            onPart(text.substring(cursor), -1)
        }
    }

    private fun encodeByteLevel(
        text: String,
        out: IntList,
    ) {
        val matcher = PRE_TOKENIZE_PATTERN.matcher(text)
        while (matcher.find()) {
            val token = matcher.group()
            val encoded = if (token.length <= MAX_CACHEABLE_PIECE_LENGTH) {
                synchronized(bpeCache) { bpeCache.getOrPut(token) { encodeWord(token) } }
            } else {
                encodeWord(token)
            }
            for (id in encoded) out.add(id)
        }
    }

    private fun encodeWord(word: String): IntArray {
        val bytes = word.toByteArray(Charsets.UTF_8)
        if (bytes.isEmpty()) return IntArray(0)
        val mapped = CharArray(bytes.size) { BYTE_TO_CHAR[bytes[it].toInt() and 0xFF] }
        val direct = vocab[String(mapped)]
        if (bytes.size == 1 && direct != null) return intArrayOf(direct)

        val symbols = ArrayList<String>(mapped.size)
        for (ch in mapped) symbols.add(ch.toString())

        while (symbols.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestFirst = ""
            var bestSecond = ""
            for (i in 0 until symbols.size - 1) {
                val a = vocab[symbols[i]] ?: continue
                val b = vocab[symbols[i + 1]] ?: continue
                val rank = merges[pairKey(a, b)] ?: continue
                if (rank < bestRank) {
                    bestRank = rank
                    bestFirst = symbols[i]
                    bestSecond = symbols[i + 1]
                }
            }
            if (bestRank == Int.MAX_VALUE) break
            var i = 0
            while (i < symbols.size - 1) {
                if (symbols[i] == bestFirst && symbols[i + 1] == bestSecond) {
                    symbols[i] = bestFirst + bestSecond
                    symbols.removeAt(i + 1)
                } else {
                    i++
                }
            }
        }
        val ids = IntArray(symbols.size)
        var count = 0
        for (sym in symbols) {
            val id = vocab[sym]
            if (id != null) ids[count++] = id
        }
        return if (count == ids.size) ids else ids.copyOf(count)
    }

    private class IntList(
        initialCapacity: Int,
    ) {
        private var data = IntArray(initialCapacity)
        private var size = 0

        fun add(value: Int) {
            if (size == data.size) data = data.copyOf(data.size * 2)
            data[size++] = value
        }

        fun toIntArray(): IntArray = data.copyOf(size)
    }

    companion object {
        internal const val MAX_BPE_CACHE_ENTRIES = 16_384
        private const val MAX_CACHEABLE_PIECE_LENGTH = 128

        private val PRE_TOKENIZE_PATTERN = Pattern.compile(
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
            Pattern.UNICODE_CHARACTER_CLASS,
        )

        private val BYTE_TO_CHAR: CharArray = run {
            val table = CharArray(256)
            val direct = HashSet<Int>()
            for (b in 33..126) direct.add(b)
            for (b in 161..172) direct.add(b)
            for (b in 174..255) direct.add(b)
            var extra = 0
            for (b in 0..255) {
                table[b] = if (b in direct) b.toChar() else (256 + extra++).toChar()
            }
            table
        }

        private fun pairKey(
            a: Int,
            b: Int,
        ): Long = (a.toLong() shl 32) or (b.toLong() and 0xFFFFFFFFL)

        fun fromFile(file: File): ModernBertTokenizer = fromJson(file.readText(Charsets.UTF_8))

        fun fromJson(json: String): ModernBertTokenizer {
            val root = JSONObject(json)
            val model = root.getJSONObject("model")
            val vocabObj = model.getJSONObject("vocab")
            val vocab = HashMap<String, Int>(vocabObj.length() * 2)
            val keys = vocabObj.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                vocab[key] = vocabObj.getInt(key)
            }

            val mergesArr = model.getJSONArray("merges")
            val merges = HashMap<Long, Int>(mergesArr.length() * 2)
            for (i in 0 until mergesArr.length()) {
                val item = mergesArr.get(i)
                val first: String
                val second: String
                if (item is JSONArray) {
                    first = item.getString(0)
                    second = item.getString(1)
                } else {
                    val text = item.toString()
                    val split = text.indexOf(' ')
                    if (split <= 0) continue
                    first = text.substring(0, split)
                    second = text.substring(split + 1)
                }
                val a = vocab[first] ?: continue
                val b = vocab[second] ?: continue
                merges[pairKey(a, b)] = i
            }

            val specialAdded = HashMap<String, Int>()
            val normalizedAdded = HashMap<String, Int>()
            val addedArr = root.optJSONArray("added_tokens")
            if (addedArr != null) {
                for (i in 0 until addedArr.length()) {
                    val entry = addedArr.getJSONObject(i)
                    val content = entry.getString("content")
                    val id = entry.getInt("id")
                    val special = entry.optBoolean("special", false)
                    val normalized = entry.optBoolean("normalized", !special)
                    if (special || !normalized) {
                        specialAdded[content] = id
                    } else {
                        normalizedAdded[content] = id
                    }
                }
            }

            return ModernBertTokenizer(
                vocab = vocab,
                merges = merges,
                specialAdded = specialAdded,
                specialRegex = compileAlternation(specialAdded.keys),
                normalizedAdded = normalizedAdded,
                normalizedRegex = compileAlternation(normalizedAdded.keys),
            )
        }

        private fun compileAlternation(tokens: Set<String>): Pattern? {
            if (tokens.isEmpty()) return null
            val sorted = tokens.sortedByDescending { it.length }
            val expr = sorted.joinToString("|") { Pattern.quote(it) }
            return Pattern.compile(expr)
        }
    }
}
