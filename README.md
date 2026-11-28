# 矩阵分片的位模式、轴覆盖与监控门槛

本项目保存可独立交换的合成张量和相关资料。输入字段含义见 [交换约定](exchange.md)，参考输入位于 examples/cases.json。

使用 Python 3.11.2。安装固定依赖后，可查看参考输入并验证资料的完整性。

```sh
python3 -m pip install -r requirements.txt
python3 -m json.tool examples/cases.json
python3 -m unittest discover -s tests -v
```

随附测试读取合成资料并检查约定涉及的代表性输入。
