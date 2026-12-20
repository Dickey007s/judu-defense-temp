# 资料范围与引用

本仓库为课程答辩临时公开材料。保留逐书聚合指标、讲解所需的五个短例、示意图、实测截图和可读的关键代码。未随附完整训练与测试语料、预训练模型、适配器、账号、服务器连接信息、课程原 PDF 或个人分工数据。

- [原文保持与精确匹配](evidence/audit_v9.json) · [三模型主表](evidence/metrics.csv) · [分组](evidence/panels.csv) · [逐书统计](evidence/books.csv) · [验证选点](evidence/curve.csv) · [汇总计数](evidence/book_counts.json)
- [技术说明](architecture.md)中的路径相对 [source/](source/) 。代码用于查阅算法与训练过程，省略了无关实验和运行依赖。共享历史配置中含旧版验证规模及其他实验组。实际交付以 [已验证运行记录](evidence/verified.json) 与 [数据核查记录](evidence/audit_v9.json) 为准。
- [样例及原始编号](demo/examples.json) 包含《北齐书》《汉书》《论语》的 [Gujilab 古籍语料固定版本](https://huggingface.co/datasets/gujilab/chinese-classical-corpus/tree/1979f15b4b749b3601fd9ee3e4111a725c079439)、[CBETA《長阿含經》T01n0001](https://github.com/cbeta-org/xml-p5/blob/7a838f655fbcc8232caccf9c155857e658452779/T/T01/T01n0001.xml) 与 [维基文库《農政全書》卷十一](https://zh.wikisource.org/w/index.php?oldid=2432620) 的短段落。样例经清洗、标点规范化和无标点输入处理，模型预测另列。课内演示引用保留出处，各材料沿用原来源的使用条件。
- 仓库不含填写后的分工表。请不要在公开仓库填写学号、个人邮箱、内部链接或服务器地址。
