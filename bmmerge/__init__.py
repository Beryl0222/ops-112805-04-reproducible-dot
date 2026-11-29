"""分布式可合并批矩阵乘的精确数值部件。

公开入口：

* :class:`~bmmerge.tensor.TensorDesc` —— 非连续张量描述（offset/strides/位模式）。
* :func:`~bmmerge.shard.compute_shard` —— 计算单个 K 轴半开区间分片。
* :class:`~bmmerge.shard.ShardComponent` —— 可合并、可序列化的部件。
* :class:`~bmmerge.monitor.BoundRegistry` / :class:`~bmmerge.monitor.EarlyReading`
  —— 缺片上界、区间早期判读及其失效。
* :mod:`bmmerge.serial` —— 跨进程交换用的确定性 JSON 序列化。

数值语义见 ``exchange.md``：binary64 位模式输入，有限积与和按实数语义精确
累加，最终只舍入一次（最近偶数），NaN/无穷/符号零规则固定。
"""

from .ieee754 import (
    QNAN_BITS,
    classify_bits,
    encode_unit_integer,
    finite_to_scaled,
    round_divide,
)
from .monitor import BadBoundError, BoundRegistry, BoundVerifier, EarlyReading, StaleReadingError
from .serial import (
    component_from_dict,
    component_to_dict,
    dumps_component,
    dumps_reading,
    loads_component,
    loads_reading,
    reading_from_dict,
    reading_to_dict,
)
from .shard import (
    ComponentError,
    CoverageOverlapError,
    LayoutSegmentError,
    MissingCoverageError,
    RedeliveryMismatchError,
    ShardComponent,
    VersionConflictError,
    compute_shard,
)
from .tensor import TensorDesc

__all__ = [
    "TensorDesc",
    "ShardComponent",
    "compute_shard",
    "ComponentError",
    "CoverageOverlapError",
    "VersionConflictError",
    "LayoutSegmentError",
    "MissingCoverageError",
    "RedeliveryMismatchError",
    "BoundRegistry",
    "BoundVerifier",
    "EarlyReading",
    "BadBoundError",
    "StaleReadingError",
    "component_to_dict",
    "component_from_dict",
    "dumps_component",
    "loads_component",
    "dumps_reading",
    "loads_reading",
    "reading_to_dict",
    "reading_from_dict",
    "classify_bits",
    "encode_unit_integer",
    "finite_to_scaled",
    "round_divide",
    "QNAN_BITS",
]
