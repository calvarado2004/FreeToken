"""Guard 1: a logic puzzle at high effort, T=1.0 / top_p=0.95. Passes when it stops on its own with
the right word (dog), no 12-gram of its own repeated more than 3 times in the reasoning (quotes of
the puzzle text do not count), no foreign script."""
import collections
import re
import sys

from common import chat, content, reasoning

P = ('A teacher writes six words on a board: "cat dog has max dim tag." She gives three students, Albert, Bernard and '
     'Cheryl each a piece of paper. The teacher explains that each piece of paper contains a different letter from one '
     'of the words written on the board and those 3 letters combined spell one of the six words above. Then she asks, '
     '"Albert, do you know the word?" Albert immediately replies yes. She asks, "Bernard, do you know the word?" He '
     'thinks for a moment and replies, "Yes." Then, she asks Cheryl the same question. She thinks and then replies, '
     '"Yes." What is the word?')
r = chat([{"role": "user", "content": P}], max_tokens=24000, temperature=1.0, top_p=0.95, think="high")
rs, ans = reasoning(r), content(r)
w = rs.split()
# a 12-gram quoted from the puzzle is the model re-reading the premise, not a loop
quoted = {" ".join(P.split()[i:i + 12]) for i in range(max(0, len(P.split()) - 11))}
grams = collections.Counter(g for g in (" ".join(w[i:i + 12]) for i in range(max(0, len(w) - 11))) if g.strip('"') not in quoted and g not in quoted)
rep = max(grams.values()) if grams else 0
foreign = len(re.findall(r"[぀-ヿ㐀-鿿가-힯Ѐ-ӿ؀-ۿ]", rs + ans))
fin = r["choices"][0]["finish_reason"]
for gram, n in grams.most_common(3):
    if n > 3:
        print(f"  repeated x{n}: {gram!r}")
ok = fin == "stop" and "dog" in ans.lower() and rep <= 3 and foreign == 0 and len(rs) > 0
print(f"finish={fin} dog={'dog' in ans.lower()} tokens={r['usage']['completion_tokens']} max12gram={rep} "
      f"foreign={foreign} reasoning_chars={len(rs)} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
