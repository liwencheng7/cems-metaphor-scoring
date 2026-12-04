DIMENSIONS = {
    "familiarity": {
        "zh": "熟悉度：普通话母语者对该表达/含义的熟悉程度。越熟悉分数越高。",
        "question": "How familiar is the expression or its meaning to a native Mandarin speaker?",
    },
    "meaningfulness": {
        "zh": "有意义性：该表达是否容易形成连贯、可理解的意义。越有意义、越容易理解，分数越高。",
        "question": "How meaningful and interpretable is the expression?",
    },
    "figurativeness": {
        "zh": "形象/比喻性：表达被理解为非字面、比喻性用法的程度。越偏比喻义，分数越高；越偏字面义，分数越低。",
        "question": "To what extent is the expression understood figuratively rather than literally?",
    },
    "valence": {
        "zh": "情感效价：表达唤起的总体情感倾向，低分偏负面，中点约为中性，高分偏正面。",
        "question": "What is the overall emotional valence evoked by the expression?",
    },
    "difficulty_raw": {
        "zh": "COGMED 原始 difficulty 均分：预测数据库中同名字段的 1–5 数值，不对分数做反向转换。原文网页的 Table 1 端点说明尚未可靠提取，因此本维只使用训练锚例映射数值方向。",
        "question": "Predict the raw COGMED `difficulty` rating on its original 1–5 numeric scale, using the labeled training examples to infer score direction. Do not reverse the score.",
    },
    "imageability": {
        "zh": "意象性：表达唤起感官或心理图像的容易程度；1 表示无图像，5 表示清楚、直接的图像。",
        "question": "How easily does the expression evoke a mental or sensory image (1=no image, 5=clear/direct image)?",
    },
    "naturalness": {
        "zh": "自然度：表达在汉语中听起来自然、合乎常见使用习惯的程度。越自然分数越高。",
        "question": "How natural and conventional does the expression sound in Mandarin Chinese?",
    },
}
