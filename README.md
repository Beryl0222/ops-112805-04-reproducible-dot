# 矩阵分片的位模式、轴覆盖与监控门槛

本项目保存可独立交换的合成张量和相关资料。输入字段含义见 [交换约定](exchange.md)，参考输入位于 examples/cases.json。

使用 Python 3.11.2。安装固定依赖后，可查看参考输入并验证资料的完整性。

```sh
python3 -m pip install -r requirements.txt
python3 -m json.tool examples/cases.json
python3 -m unittest discover -s tests -v
```

随附测试读取合成资料并检查约定涉及的代表性输入。

## 分布式精确部件 `bmmerge`

`bmmerge/` 是按交换约定实现的 CPU 分布式可合并批矩阵乘数值部件，设计细节见
[DESIGN.md](DESIGN.md)。有限乘积在 scale 2^-2148 下是整数，用任意精度大整数
精确累加，**只在最终定稿做一次 binary64 最近偶数舍入**；不保留单个乘积，
也没有与指数范围或项数相关的近似。

库调用：

```python
from bmmerge import TensorDesc, compute_shard, BoundRegistry, BoundVerifier, EarlyReading

a = TensorDesc.from_dict(data["A"])          # 支持负步长、零步长广播
b = TensorDesc.from_dict(data["B"])
s0 = compute_shard(a, b, (0, 3), "r1", "left-A", "right-A")
s1 = compute_shard(a, b, (3, 6), "r1", "left-A", "right-A")
bits = s0.merged(s1).finalize()              # 完整覆盖后单次舍入，binary64 位模式

reading = EarlyReading(BoundRegistry.from_monitor(monitor), s0).build()
reading.decision((0, 0, 0))                  # "below" | "above" | "wait"
reading.missing_ranges()                     # 可查询的缺片半开区间
```

跨进程交换用确定性 JSON 凭据（`dumps_component`/`loads_component`），支持
乱序合并与不同切分消费；重叠覆盖、版本冲突、严格重送不一致、布局段缺失
都会显式报错，而不是靠数值求和隐藏。坏上界或数值版本不符的补片会让早期
判读失效，并记录关联的监控、数据身份与区间。

命令行（本地与跨进程同一语义）：

```sh
python3 -m bmmerge shard   examples/cases.json 0 3 --revision r1 --left-id left-A --right-id right-A > s0.json
python3 -m bmmerge shard   examples/cases.json 3 6 --revision r1 --left-id left-A --right-id right-A > s1.json
python3 -m bmmerge merge   s1.json s0.json > merged.json     # 乱序安全
python3 -m bmmerge finalize merged.json
python3 -m bmmerge reading examples/cases.json s0.json --monitor early
```

