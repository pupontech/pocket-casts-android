package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class ModernBertTokenizerTest {
    @Test
    fun `BPE cache stays bounded and evicted words still encode identically`() {
        val tokenizer = ModernBertTokenizer.fromJson(
            """{"model":{"vocab":{"a":1,"b":2},"merges":[]}}""",
        )
        val original = tokenizer.encode("ba")
        repeat(ModernBertTokenizer.MAX_BPE_CACHE_ENTRIES + 20) { index ->
            val word = (index + 4).toString(2).replace('0', 'a').replace('1', 'b')
            tokenizer.encode(word)
        }
        assertEquals(ModernBertTokenizer.MAX_BPE_CACHE_ENTRIES, tokenizer.bpeCacheSize)
        assertArrayEquals(intArrayOf(2, 1), original)
        assertArrayEquals(original, tokenizer.encode("ba"))
        assertEquals(ModernBertTokenizer.MAX_BPE_CACHE_ENTRIES, tokenizer.bpeCacheSize)
    }
}
