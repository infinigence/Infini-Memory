The benchmark rubrics and evaluation prompts retain their upstream licenses.

Mem-Gallery: https://github.com/YuanchenBei/Mem-Gallery (snapshot copied from pre-redesign commit 17c2741).
WorldMemArena: https://github.com/UCSB-AI/WorldMemArena commit 15ea25b723d9c4fb35e8062037aec6a5601e4442.
The memory service never receives these rubrics or reference answers.

MEMLENS: https://github.com/xrenaf/MEMLENS commit 77f3ab9a52fa2d6a17978e2dffe80438a4ecced2 (MIT).
The default judge uses the task criteria and examples with a binary JSON response.
The [fixed-answer panel](../../../../tools/memlens_judges.py) uses the upstream
prompt ending and verdict parser. See [the MIT license](memlens-LICENSE).

MemEye: https://github.com/MinghoKwok/MemEye commit 0358e70d714980980dfd8c87903384db474f0b16 (Apache-2.0, see memeye-LICENSE).
benchmark/llm_judge.txt is retained as memeye.txt; MCQ letter extraction and judge
score coercion are ported in memeye_scoring.py.
The route illustration and pipeline thumbnails in the Mem-Sense README
adapt Outdoor Navigation Q23 from the July snapshot
[MemEyeBench/MemEye](https://huggingface.co/datasets/MemEyeBench/MemEye/tree/f139f89d08bf0f66986153b5ff010cac24ba383d).
Source media retain their respective terms.

The Mem-Gallery direct-answer tool uses the system and dialogue prompts,
AR/CD/VS instructions and exact-match normalization from
[YuanchenBei/Mem-Gallery at a93959e1e978](https://github.com/YuanchenBei/Mem-Gallery/tree/a93959e1e978a6a7d77798ae92c2ffe41c538c62/benchmark).
See [the MIT license](gallery-LICENSE), [prompt snapshot](../../../../tools/gallery_prompts.json)
and [evaluation script](../../../../tools/gallery_direct.py).
