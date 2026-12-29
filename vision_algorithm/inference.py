# vision_algorithm/inference.py
import numpy as np

# from sympy import divisors
#何时应该使用 SymPy 的 divisors
#当需要处理非常大的整数（n > 10^6）
#当需要进行符号数学计算时
#当需要处理特殊数字类型时
#当在数学密集型项目中使用，且已依赖SymPy

import math

from ..utils.common_utils import get_max_scalar
from ..utils.logger import logger


# -------------------- 其他工具函数（保持原逻辑，仅修正参数传递） --------------------
def divisors(n: int):
    """获取整数的所有正约数，包含1和自身"""
    logger.debug(f"计算约数: n = {n}")
    if n <= 0:
        logger.debug("n<=0, 返回空列表")
        return []
    i = 1
    divs = []
    while i * i <= n:
        if n % i == 0:
            divs.append(i)
            if i != n // i:
                divs.append(n // i)
        i += 1
    # 对约数排序以便更清晰展示
    divs.sort()
    logger.debug(f"发现约数: {divs}")
    return divs

def exact_unit_step(left_size: float, right_size: float, unit_step: float = 32, max_iter: int = None):
    """找到严格符合 unit_step 整倍数，且能在最大迭代步数内最多步数精准探测全部范围的最佳步值列表、步长、步数、右侧偏移值。"""
    
    logger.debug(f"开始计算: left_size={left_size}, right_size={right_size}, unit_step={unit_step}, max_iter={max_iter}")
    
    # 1. 参数校验
    if unit_step <= 0 or left_size < 0 or right_size < 0:
        error_msg = f"参数不合法: unit_step={unit_step}, left_size={left_size}, right_size={right_size}"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    if right_size < left_size:
        logger.warning(f"right_size < left_size, 交换数值: {right_size} < {left_size}")
        left_size, right_size = right_size, left_size
    
    if left_size == right_size:
        logger.debug("left_size 等于 right_size, 返回空结果")
        return [], 0, 0, 0
    
    if max_iter is not None and max_iter < 2:
        error_msg = f"max_iter 必须 ≥2 (至少包含起点和终点), 当前值: {max_iter}"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    # 2. 起点对齐：大于等于left_size的最小unit_step整倍数
    start_ratio = left_size / unit_step
    k0 = math.ceil(start_ratio)
    s0 = k0 * unit_step
    logger.debug(f"起点计算: 比率={start_ratio:.4f}, 整数倍 k0={k0}, 对齐起点={s0:.2f}, (对齐差={s0-left_size:.2f})")
    
    # 3. 终点候选：大于等于right_size的最小整倍数(m0)及其+1(m0+1)
    end_ratio = right_size / unit_step
    m0 = math.ceil(end_ratio)
    logger.debug(f"终点计算: 比率={end_ratio:.4f}, 整数倍 m0={m0}")
    
    # 4. 候选终点列表：当起点终点整数倍相同时，只保留m0+1
    candidates = []
    if m0 == k0:
        logger.warning("起点和终点整数倍相同, 添加m0+1为唯一候选")
        candidates = [m0 + 1]
    else:
        candidates = [m0, m0 + 1]
    logger.debug(f"候选终点列表: k0={k0}, 候选 m 值={candidates}")
    
    # 5. 处理 max_iter为 None 的情况
    if max_iter is None:
        logger.info("max_iter=None, 使用连续步长策略")
        last_point = candidates[0] * unit_step
        step_count = candidates[0] - k0
        step_list = [s0 + i * unit_step for i in range(step_count + 1)]
        offset = last_point - right_size
        logger.debug(f"连续步长方案: 步数={len(step_list)}, 终点偏移={offset:.2f}, 探测值={step_list}")
        return step_list, unit_step, len(step_list), offset
    
    # 6. 处理 max_iter=2 的特殊情况
    if max_iter == 2:
        logger.info("max_iter=2, 使用两点方案")
        last_point = candidates[0] * unit_step
        step_list = [s0, last_point]
        step_len = last_point - s0
        offset = last_point - right_size
        logger.debug(f"两点方案: 步长={step_len}, 终点偏移={offset:.2f}, 探测值={step_list}")
        return step_list, step_len, 2, offset
    
    # 7. 对每个候选终点进行分解优化
    steps_limit = max_iter - 1  # 最大段数（步数-1）
    solutions = []
    logger.debug(f"开始遍历候选终点 (最大段数限制={steps_limit})")
    
    for m in candidates:
        logger.debug(f"处理候选终点: m={m}, {unit_step} 的整倍数")
        diff = m - k0
        logger.debug(f"计算跨度 diff:{diff} = (m:{m} - k0:{k0})")
        
        # 确保步长段数有效
        if diff <= 0:
            logger.warning(f"跨度 {diff}<=0, 跳过候选")
            continue
        
        # 获取所有约数并筛选有效值
        all_divisors = divisors(diff)
        logger.debug(f"所有约数: {all_divisors}")
        valid_divisors = [d for d in all_divisors if 1 <= d <= steps_limit]
        logger.debug(f"有效约数: {valid_divisors} (在 1-{steps_limit} 范围内)")
        
        if not valid_divisors:
            logger.warning("无有效约数, 跳过候选")
            continue
        
        # 选择最大有效约数（增加点数）
        k = max(valid_divisors)
        seg_multiple = diff // k  # 每段的unit_step倍数
        step_count_val = k + 1
        last_point_val = m * unit_step
        offset_val = last_point_val - right_size
        
        logger.debug(f"候选方案: "
                     f"段数={k}, "
                     f"倍数={seg_multiple}, "
                     f"点数={step_count_val}, "
                     f"偏移={offset_val:.2f}, "
                     f"步长={seg_multiple * unit_step}")
        
        solutions.append((offset_val, step_count_val, m, k, seg_multiple))
    
    # 8. 处理无合适候选方案的情况
    if not solutions:
        logger.warning("无可用解决方案, 退回到两点方案")
        last_point = candidates[0] * unit_step
        step_list = [s0, last_point]
        step_len_val = last_point - s0
        offset_val = last_point - right_size
        logger.debug(f"退回到两点方案: 点={step_list}, 步长={step_len_val}, 偏移={offset_val}")
        return step_list, step_len_val, 2, offset_val
    
    # 9. 选择最优解：优先满足点数要求，其次偏移最小
    logger.debug(f"评估候选方案 (总数={len(solutions)})")
    
    # 优先选择点数≥max_iter的方案
    valid_solutions = [sol for sol in solutions if sol[1] >= max_iter]
    
    if valid_solutions:
        # 在满足点数要求的方案中选偏移最小的
        best_solution = min(valid_solutions, key=lambda x: x[0])
        logger.debug(f"选择满足点数要求({max_iter}+)的最佳方案")
    else:
        # 没有满足点数要求的方案时，选择点数最多的
        best_solution = max(solutions, key=lambda x: x[1])
        logger.warning(f"无满足点数要求({max_iter})的方案，选择点数最多({best_solution[1]})的方案")
    
    offset_val, step_count, m, k, seg_multiple = best_solution
    logger.debug(f"选择最优方案: "
                f"m={m}, k={k}, "
                f"点数={step_count}, "
                f"倍数={seg_multiple}, "
                f"偏移={offset_val:.4f}")
    
    # 10. 构造返回结果
    step_len_val = seg_multiple * unit_step
    step_list = [s0 + i * step_len_val for i in range(step_count)]
    
    logger.debug(f"最终步长列表: {step_list}")
    logger.debug(f"步长={step_len_val}, 点数={step_count}, 偏移={offset_val}")
    
    return step_list, step_len_val, step_count, offset_val

# 动态步长策略
def dynamic_step(
        left: int, 
        right: int, 
        base_step: int = 32, 
        max_iter: int = 3, 
    ) -> int:
    """
    融合局部最优下降策略与 L-M 算法思想，动态调整步长
    """
    # 滑动窗口：传感网络中误差有界的分段逼近数据压缩算法
    # https://www.jos.org.cn/jos/article/pdf/3951
    # L-M算法: 南方测绘推荐 | 中国科学院白云鹏：水下视觉SLAM分段式光束平差算法
    # https://mp.weixin.qq.com/s?__biz=MzA5ODA1MjkxOQ==&mid=2650148761&idx=1&sn=948aa0b3502715f61b5a1906211a7f5f
    span = right - left
    min_step = max(base_step // 4, 8)  # 任务调度保护机制
    
    if span > base_step * max_iter:
        return max(base_step, base_step * 2)  # 初始阶段大步探索
    else:
        return max(base_step // 2, min_step, base_step)  # 精细阶段缩小步长

# 区间调整策略
def adjust_search_range(
    best_size,  # 截至目前的最佳尺寸（对应最佳评价值的尺寸）
    curr_left,  # 当前区间的左边界
    curr_right,  # 当前区间的右边界
    step_value,  # 当前步长
    orig_left,  # 原始区间的左边界
    orig_right  # 原始区间的右边界
):
    """结合修剪策略与波动系数（修正后）"""
    # 添加空值保护
    if best_size is None:
        return curr_left + step_value, curr_right - step_value
    
    orig_span = orig_right - orig_left
    if orig_span == 0:
        volatility = 0.0
    else:
        # 修正：波动系数基于区间相对变化，而非绝对长度
        volatility = abs((curr_right - curr_left) - orig_span) / orig_span
    
    adjust_factor = 1.618 + 0.5 * volatility  # 动态区间扩展
    new_left = max(best_size - int(step_value * adjust_factor), orig_left)
    new_right = min(best_size + int(step_value * (2 - adjust_factor)), orig_right)
    
    # 强制包含最佳尺寸（避免区间偏离）
    new_left = min(new_left, best_size)
    new_right = max(new_right, best_size)
    
    return new_left, new_right

def generate_candidates(
    left_size: float,  # 当前搜索区间左边界（用户指定参数名）
    right_size: float,  # 当前搜索区间右边界（用户指定参数名）
    unit_step: float = 32,  # 最小单位步长限制（支持 int/float）
    history_sizes: list = [],  # 历史候选尺寸列表（用于去重）
    max_iter: int = None,  # 最大迭代步数限制
    explore_ratio: float = None,  # 探索比例系数（0-1之间）
) -> tuple[list[float], float]:  # 返回候选列表（类型与 unit_step 一致）, 当前步长
    """ 按单位步长、最大迭代步数、探索系数组合策略生成候选尺寸 """
    logger.debug(f"left_size: {left_size}, right_size: {right_size}, unit_step: {unit_step}, history_sizes: {history_sizes}, max_iter: {max_iter}, explore_ratio: {explore_ratio}")
    
    # ---------------------- 1：处理无效区间 ----------------------
    if left_size >= right_size:
        logger.warning(f"无效搜索区间：左边界 {left_size} ≥ 右边界 {right_size}")
        return [], unit_step  # 返回空候选和默认步长

    # ---------------------- 2：生成动态步长候选（强制包含左右边界） ----------------------
    # 修正 exact_unit_step 调用（参数名与用户一致）
    dynamic_step_list, best_step_value, best_iter, _ = exact_unit_step(
        left_size=left_size,
        right_size=right_size,
        unit_step=unit_step,
        max_iter=max_iter or (int((right_size - left_size) / unit_step) + 1)  # max_iter为None时覆盖整个区间
    )
    
    # 强制补充左右边界（避免 exact_unit_step 遗漏）
    if dynamic_step_list and dynamic_step_list[0] != left_size:
        dynamic_step_list.insert(0, left_size)
    if dynamic_step_list and dynamic_step_list[-1] != right_size:
        dynamic_step_list.append(right_size)

    # ---------------------- 3：生成探索比例候选（适配 unit_step 类型） ----------------------
    explore_ratio_list = []
    if explore_ratio is not None and 0 < explore_ratio < 1:
        span = right_size - left_size
        if span > 0:
            right = right_size
            golden_ratio = 0.618  # 黄金分割比例
            max_subdivisions = 5  # 限制细分次数（防无限循环）
            for _ in range(max_subdivisions):
                # 计算目标值（确保在区间内且 ≥ 最小步长）
                target = max(right - explore_ratio * span, left_size + unit_step)
                # 对齐到 unit_step 的整数倍（保留与 unit_step 同精度）
                ratio_step_value = round((target - left_size) / unit_step) * unit_step + left_size
                if ratio_step_value not in explore_ratio_list:
                    explore_ratio_list.append(ratio_step_value)
                right = target
                if right - left_size < unit_step:  # 接近左边界时停止
                    break

    # ---------------------- 4：合并候选并去重（适配 unit_step 类型） ----------------------
    # 合并策略1/2和策略3的候选（取交集）
    candidates = list(set(dynamic_step_list) & set(explore_ratio_list)) if explore_ratio_list else dynamic_step_list
    
    # 去重历史尺寸（至少保留一个候选）
    candidates = list(set(candidates) - set(history_sizes))
    if not candidates:
        logger.warning("所有候选被历史覆盖，回退到动态步长")
        candidates = dynamic_step_list  # 回退到动态步长（可能含重复）
        candidates = sorted(list(set(candidates)))  # 去重后排序

    # ---------------------- 5：兜底逻辑（确保候选非空） ----------------------
    if not candidates:
        logger.error("候选生成失败，返回空列表")
        return [], best_step_value

    # ---------------------- 6：适配 unit_step 类型（关键修复！） ----------------------
    # 若 unit_step 是整数，强制输出整数列表；否则保留浮点数
    if isinstance(unit_step, int):
        candidates = [int(round(v)) for v in candidates]  # 四舍五入转整数
        # 确保转换后仍在区间内（避免精度丢失）
        candidates = [v for v in candidates if left_size <= v <= right_size]

    # 按从小到大排序并返回
    candidates = sorted(candidates)
    return candidates, best_step_value

def should_terminate(
        left_size: int,
        right_size: int,
        best_value: float,
        target_value: float,
        history: dict,
        termination_cfg: dict = {
            "unit_step": 64,          # 最小搜索间隔
            "max_iterations": 10,        # 最大迭代次数
            "stagnation_limit": 3,       # 允许的性能停滞次数
            "zero_tolerance": True,      # 全零置信度是否触发终止
            "step_tolerance": 2          # 步长与基础步长的比例阈值
        }
    ) -> bool:
    """
    智能终止条件判断模块（支持8种终止条件）

    Parameters:
        left_size: 当前搜索左边界
        right_size: 当前搜索右边界
        best_value: 历史最佳指标值
        target_value: 目标阈值
        history: 记录字典（需包含"sizes"和"values"）
        termination_cfg: 终止条件配置

    Returns:
        bool: 是否终止搜索
    """
    # 基础参数解包
    logger.debug(f"left_size: {left_size}, right_size: {right_size}, best_value: {best_value}, target_value: {target_value}, history: {str(history)[:100]}, termination_cfg = {termination_cfg}")
    min_interval = 2 * termination_cfg["unit_step"]
    max_iter = termination_cfg["max_iterations"]
    stagnation = termination_cfg["stagnation_limit"]
    zero_tol = termination_cfg["zero_tolerance"]
    step_tol = termination_cfg["step_tolerance"]

    if max_iter is not None:
        # 条件1: 迭代次数超限
        if len(history["sizes"]) >= max_iter * (right_size - left_size) // min_interval:
            print(f"Terminate: max iterations {max_iter} reached")
            return True

        # 条件2: 连续 N 次性能无提升（类似早停机制）
        if len(history["values"]) >= stagnation:
            last_values = history["values"][-stagnation:]
            if max(last_values) - min(last_values) < 1e-6:
                print(f"Terminate: stagnation for {stagnation} rounds")
                return True

        # 条件3: 全零置信度提前退出（目标检测特有条件）
        if zero_tol and all(v == 0 for v in history["values"]):
            print("Terminate: all zero confidence")
            return True

    # 条件4: 搜索区间小于最小间隔
    if (right_size - left_size) < min_interval:
        print(f"Terminate: interval {right_size-left_size} < {min_interval}")
        return True

    # 条件5: 达到目标性能阈值
    if best_value >= target_value:
        print(f"Terminate: best_value {best_value} >= target {target_value}")
        return True

    # 条件6: 步长变化超出容忍范围（防止无效震荡）
    if len(history["sizes"]) > 1:
        steps = [abs(history["sizes"][i+1] - history["sizes"][i]) 
                for i in range(len(history["sizes"])-1)]
        avg_step = sum(steps) / len(steps)
        if avg_step > min_interval * step_tol:
            print(f"Terminate: step size {avg_step} exceeds tolerance")
            return True

    # 条件7: 历史重复搜索模式检测（防御性编程）
    if len(history["sizes"]) > 5:
        last_sizes = history["sizes"][-5:]
        if len(set(last_sizes)) < 3:  # 超过60%重复
            print("Terminate: repeated search pattern detected")
            return True

    # 条件8: 边界超出原始范围（保护性终止）
    if left_size < history.get("orig_left", left_size) or \
       right_size > history.get("orig_right", right_size):
        print("Terminate: boundary out of original range")
        return True

    # 条件9: 趋势预测终止条件
    # 基于动态控制策略与自适应步长的布谷鸟搜索算法—DCCS《An Evolutionary Dynamic Control Cuckoo Search Algorithm》
    # https://mp.weixin.qq.com/s?__biz=Mzg5NDk3NDI1Mw==&mid=2247484089&idx=1&sn=dba5d0b228432bf824dd50ddbfa4c857
    if len(history["values"]) > 5:
        last_values = np.array(history["values"][-5:])
        slope = np.polyfit(range(5), last_values, 1)[0]
        if slope < -0.1 * target_value:
            print("Terminate: significant performance drop detected")
            return True

    return False


# -------------------- 公共执行函数 --------------------
def _execute_evaluation(
    left_size: float,      # 当前搜索左边界
    right_size: float,     # 当前搜索右边界
    candidates: list[float], # 待评估尺寸列表
    target_value: float,   # 置信度阈值
    unit_step: float,      # 最小单位步长
    max_iter: int,         # 最大迭代次数
    inference_func,        # 推理函数
    get_value_func,        # 置信度提取函数
    history: dict,         # 历史记录
    **kwargs
):
    """
    修复版本：确保所有尝试的尺寸都记录在历史中，避免重复评估
    """
    # 初始化变量
    best_value = -float("inf")
    best_size = None
    best_result = None
    iter_count = 1
    MAX_TOTAL_ITER = 100
    
    # 强制初始化历史记录
    if not isinstance(history, dict) or "orig_left" not in history:
        history = {
            "sizes": [],
            "values": [],
            "iterations": [],
            "best_result": None,
            "best_size": None,
            "best_value": -float("inf"),
            "orig_left": left_size,
            "orig_right": right_size
        }
    
    # 主循环
    try:
        while iter_count <= MAX_TOTAL_ITER:
            # 候选列表为空时的后备方案
            if not candidates:
                logger.warning("候选列表为空，使用边界中值")
                candidates = [(left_size + right_size) // 2]

            logger.info(f"Iter {iter_count}: 候选尺寸={candidates}, 当前最佳值={best_value:.4f}")

            # 记录所有尝试的尺寸，无论成功与否
            for size in candidates:
                curr_value = 0.0  # 默认值
                result = None

                try:
                    # 执行推理
                    result = inference_func(size=size, **kwargs)

                    # 处理空结果
                    if result is None or not result:
                        logger.warning(f"Iter {iter_count}: 尺寸 {size} 推理结果为空")
                        curr_value = 0.0
                    else:
                        # 提取置信度值
                        raw_conf = get_value_func("conf", data=result)
                        curr_value = get_max_scalar(raw_conf)  # 转换标量值
                        logger.debug(f"Iter {iter_count}: 尺寸 {size} 原始置信度={raw_conf}, 标量置信度={curr_value:.4f}")
                        # 无效值处理
                        if curr_value is None or not isinstance(curr_value, (int, float)):
                            logger.warning(f"Iter {iter_count}: 尺寸 {size} 无效值({curr_value})，设为 0.0")
                            curr_value = 0.0

                    # 更新最佳值
                    if curr_value > best_value:
                        best_value = curr_value
                        best_size = size
                        best_result = result
                        # 更新历史中的最佳记录
                        history["best_value"] = best_value
                        history["best_size"] = best_size
                        history["best_result"] = best_result
                        logger.debug(f"发现更优值: 尺寸={size}, 值={best_value:.4f}")

                except Exception as eval_e:
                    # 捕获单个候选评估中的异常
                    logger.error(f"评估尺寸 {size} 失败: {str(eval_e)}")
                    # 不更新最佳值，但继续记录

                # 关键修复：所有尺寸都必须记录到历史（成功或失败）
                history["sizes"].append(float(size))
                history["values"].append(float(curr_value))
                history["iterations"].append(iter_count)

                # 检查终止条件
                termination_cfg = {
                    "unit_step": unit_step,
                    "max_iterations": max_iter,
                    "stagnation_limit": max(3, max_iter//2),
                    "zero_tolerance": False,
                    "step_tolerance": 2
                }
                if should_terminate(
                    left_size=left_size,
                    right_size=right_size,
                    best_value=best_value,
                    target_value=target_value,
                    history=history,
                    termination_cfg=termination_cfg
                ):
                    logger.info(f"触发终止条件，当前最优：尺寸={best_size} (值={best_value:.4f})")
                    return best_result, best_size, best_value, history
            
            # 新增终止条件：所有候选均失败
            if all(v == 0.0 for v in history["values"][-len(candidates):]):
                logger.warning("所有候选均评估失败，强制终止")
                return best_result, best_size, best_value, history
            
            # 调整搜索区间（使用原始边界）
            orig_left = history.get("orig_left", left_size)
            orig_right = history.get("orig_right", right_size)
            new_left, new_right = adjust_search_range(
                best_size, 
                min(candidates), 
                max(candidates), 
                unit_step, 
                orig_left,
                orig_right
            )
            
            # 区间失效检查
            if new_left >= new_right:
                logger.warning("搜索区间失效，提前终止")
                return best_result, best_size, best_value, history
            
            # 生成新候选（关键：使用历史去重）
            new_candidates, step_value = generate_candidates(
                left_size=new_left,
                right_size=new_right,
                unit_step=unit_step,
                history_sizes=history["sizes"],  # 包含所有尝试过的尺寸
                max_iter=max(2, max_iter - iter_count)
            )
            
            # 候选为空处理
            if not new_candidates:
                logger.warning("新候选列表为空，使用边界点")
                new_candidates = [new_left, (new_left + new_right) // 2, new_right]
            
            candidates = new_candidates
            iter_count += 1
        
        logger.warning(f"全局迭代次数超限（{MAX_TOTAL_ITER}），强制终止")
        return best_result, best_size, best_value, history
    
    except Exception as main_e:
        # 捕获主循环中的异常
        logger.error(f"_execute_evaluation 失败: {str(main_e)}")
        
        # 后备结果处理
        if best_result is None:
            logger.warning("尝试创建后备结果")
            try:
                mid_size = (history["orig_left"] + history["orig_right"]) // 2
                best_result = inference_func(size=mid_size, **kwargs)
                best_value = get_value_func("conf", data=best_result) if best_result else 0.0
                best_size = mid_size
                # 记录后备结果
                history["sizes"].append(mid_size)
                history["values"].append(best_value)
                history["best_result"] = best_result
            except:
                best_result = None
                best_value = 0.0
                best_size = None
        
        return best_result, best_size, best_value, history


# -------------------- Valid模式实现 --------------------
def _valid_mode(
        left_size: float,  # 搜索范围最小尺寸
        right_size: float,  # 搜索范围最大尺寸
        unit_step: float,  # 最小单位步长
        inference_func,  # 推理函数
        get_value_func,  # 提取置信度函数
        target_value: float,  # 置信度阈值（触发终止）
        max_iter: int,  # 最大迭代次数（Valid模式忽略）
        **kwargs
    ):
    """严格覆盖全范围的验证模式（无视max_iter）"""
    logger.info(f"进入Valid模式，范围[{left_size}, {right_size}], 步长{unit_step}, 置信度阈值{target_value}")

    # 生成全量候选尺寸（unit_step整数倍）
    start = math.ceil(left_size / unit_step) * unit_step
    end = math.floor(right_size / unit_step) * unit_step
    if start > end:
        logger.warning("Valid 模式下未找到合法候选尺寸")
        return None, None, 0.0, {"sizes": [], "values": []}

    candidates = list(range(start, end + unit_step, unit_step))
    logger.info(f"生成 Valid 候选尺寸: {candidates}")

    # 评估所有候选
    best_value = -float("inf")
    best_size = None
    best_result = None
    history = {"sizes": [], "values": [], "best_result": None}

    for size in candidates:
        result = inference_func(size=size, **kwargs)
        # 提取置信度值
        raw_conf = get_value_func("conf", data=result)
        curr_value = get_max_scalar(raw_conf)  # 转换标量值

        # 更新最优记录
        if curr_value > best_value:
            logger.info(f"当前尺寸 {size} 评价值: {curr_value}， 当前最优尺寸 {best_size} 评价值: {best_value:.4f}")
            best_value = curr_value
            best_size = size
            best_result = result
        else:
            logger.debug(f"当前尺寸 {size} 评价值: {curr_value}， 当前最优尺寸 {best_size} 评价值: {best_value:.4f}")

        # 记录历史
        history["sizes"].append(size)
        history["values"].append(curr_value)

        # 不终止检测：达到置信度阈值
        #if best_value >= target_value:
        #    logger.info(f"触发置信度阈值终止，当前最佳尺寸={best_size} (值={best_value:.4f})")
        #    break

    logger.info(f"Valid 模式完成，最优尺寸 {best_size} 评价值: {best_value:.4f})")
    return best_result, best_size, best_value, history


# -------------------- Easy模式实现 --------------------
def _easy_mode(
        left_size: float,  # 搜索范围最小尺寸
        right_size: float,  # 搜索范围最大尺寸
        unit_step: float,  # 最小单位步长
        max_iter: int,  # 最大迭代次数
        inference_func,  # 推理函数
        get_value_func,  # 提取置信度函数
        target_value: float,  # 置信度阈值（触发终止）
        history: dict,  # 历史记录
        **kwargs
    ):
    """基础步长+最大迭代限制模式"""
    logger.info(f"进入 Easy 模式，范围 [{left_size}, {right_size}], 步长 {unit_step}, 最大迭代 {max_iter}, 置信度阈值 {target_value}")

    # 生成候选尺寸（基于exact_unit_step）
    candidates, step_value = generate_candidates(
        left_size=left_size,
        right_size=right_size,
        unit_step=unit_step,
        history_sizes=history["sizes"],
        max_iter=max_iter
    )

    # 执行评估（带终止条件）
    return _execute_evaluation(
        left_size=left_size,
        right_size=right_size,  # 终止条件的右边界（非尺寸）
        candidates=candidates,
        target_value=target_value,
        unit_step=unit_step,
        max_iter=max_iter,
        inference_func=inference_func,
        get_value_func=get_value_func,
        history=history,
        **kwargs
    )


# -------------------- Smart模式实现 --------------------
def _smart_mode(
    left_size: float,  # 搜索范围最小尺寸（与父函数参数名一致）
    right_size: float,  # 搜索范围最大尺寸（与父函数参数名一致）
    unit_step: float,  # 最小单位步长（像素）
    max_iter: int,  # 最大迭代次数
    inference_func,  # 推理函数
    get_value_func,  # 提取置信度函数
    target_value: float,  # 置信度阈值（触发终止）
    history: dict,  # 历史记录（传入引用，直接修改）
    **kwargs
):
    """智能分阶段策略模式（修正后）"""
    logger.info(f"进入 Smart 模式，范围 [{left_size}, {right_size}], 步长 {unit_step}, 最大迭代 {max_iter}, 置信度阈值 {target_value}")

    # 初始化全局最佳值（关键修复！）
    global_best_value = -float("inf")
    global_best_size = None
    global_best_result = None

    # 计算全量候选数量（使用父函数传递的 left_size 和 right_size）
    total_candidates = len(generate_candidates(left_size, right_size, unit_step, max_iter=None)[0])
    if total_candidates <= max_iter:
        logger.info(f"全量候选数({total_candidates}) <= 最大迭代数({max_iter})，切换为 Easy 模式")
        result = _easy_mode(
            left_size=left_size,
            right_size=right_size,
            unit_step=unit_step,
            max_iter=max_iter,
            inference_func=inference_func,
            get_value_func=get_value_func,
            target_value=target_value,
            history=history,
            **kwargs
        )
        # 确保返回完整4值
        if len(result) != 4:
            logger.error(f"_easy_mode 返回值数量错误（预期4，实际{len(result)}）: {result}")
            raise ValueError("函数返回值数量异常")
        return result

    # 分两阶段执行
    first_iter = max_iter // 2
    logger.info(f"阶段1：使用{first_iter}次迭代执行 Easy 模式")

    # 阶段1候选生成（使用父函数的 left_size 和 right_size）
    phase1_candidates, _ = generate_candidates(
        left_size=left_size,
        right_size=right_size,
        unit_step=unit_step,
        max_iter=first_iter
    )

    # 阶段1评估（更新全局最佳值）
    try:
        # 确保返回完整4值
        best_result1, best_size1, best_val1, history1 = _execute_evaluation(
            left_size=left_size,
            right_size=right_size,  # 父函数的右边界作为终止右边界
            candidates=phase1_candidates,
            target_value=target_value,
            unit_step=unit_step,
            max_iter=first_iter,
            inference_func=inference_func,
            get_value_func=get_value_func,
            history=history,
            **kwargs
        )
    except Exception as e:
        logger.error(f"阶段1 执行失败: {str(e)}")
        # 异常时返回默认值
        return None, None, -float("inf"), history

    # 更新全局最佳值
    if best_val1 > global_best_value:
        global_best_value = best_val1
        global_best_size = best_size1
        global_best_result = best_result1

    # ---------------------- 阶段1触发终止时直接返回 ----------------------
    # 检查是否触发终止条件（最佳值≥目标值）
    if best_val1 >= target_value:
        logger.info(f"阶段1 触发终止条件，当前最优：尺寸={best_size1} (值: {best_val1:.4f}), history 长度={len(history1["sizes"])}")
        # 直接返回阶段1结果（不执行阶段2）
        return global_best_result, global_best_size, global_best_value, history1

    # 阶段2边界：取阶段1的最佳两个尺寸
    top2_sizes = sorted(history1["sizes"], key=lambda x: history1["values"][history1["sizes"].index(x)], reverse=True)[:2]
    new_left, new_right = sorted(top2_sizes)

    # 调整剩余迭代次数
    remaining_iter = max_iter - first_iter
    remaining_iter = max(remaining_iter, 1)  # 至少1次

    logger.info(f"阶段2：使用剩余{remaining_iter}次迭代，在范围 [{new_left}, {new_right}] 执行 Easy 模式")
    phase2_candidates, _ = generate_candidates(
        left_size=new_left,  # 新左边界（来自阶段1最佳）
        right_size=new_right,  # 新右边界（来自阶段1最佳）
        unit_step=unit_step,
        history_sizes=history1["sizes"],
        max_iter=remaining_iter
    )

    # 执行阶段2评估（更新全局最佳值）
    try:
        # 确保返回完整4值
        best_result2, best_size2, best_val2, history2 = _execute_evaluation(
            left_size=left_size,
            right_size=right_size,  # 父函数的右边界作为终止右边界
            candidates=phase2_candidates,
            target_value=target_value,
            unit_step=unit_step,
            max_iter=remaining_iter,
            inference_func=inference_func,
            get_value_func=get_value_func,
            history=history,
            **kwargs
        )
    except Exception as e:
        logger.error(f"阶段2执行失败: {str(e)}")
        # 异常时返回全局最佳值
        return global_best_result, global_best_size, global_best_value, history

    # 更新全局最佳值
    if best_val2 > global_best_value:
        global_best_value = best_val2
        global_best_size = best_size2
        global_best_result = best_result2

    # 合并历史记录（保留阶段1和阶段2的所有记录）
    history["iterations"].extend([i + first_iter for i in history1["iterations"]])
    # 确保历史记录中的最佳值是全局最大值
    history["best_result"] = global_best_result
    history["best_size"] = global_best_size
    history["best_value"] = global_best_value

    # 返回完整4值
    return global_best_result, global_best_size, global_best_value, history


def generic_segment_alg(
        left_size: float,  # 搜索范围：最小尺寸
        right_size: float,  # 搜索范围：最大尺寸
        unit_step: float = 32,  # 最小单位步长限制
        max_iter: int = 10,  # 最大迭代次数
        target_value: float = None,  # 目标评价/置信度值
        inference_func=None,  # 推理函数
        get_value_func=None,  # 提取置信度的函数
        mode: str = "easy",  # 搜索模式
        **kwargs
    ):
    """
    支持三种搜索模式的通用分段算法
    
    参数:
        left_size: 搜索范围的最小尺寸
        right_size: 搜索范围的最大尺寸
        unit_step: 最小单位步长限制
        max_iter: 最大迭代次数
        target_value: 置信度阈值
        inference_func: 推理函数
        get_value_func: 提取置信度的函数
        mode: 搜索模式
    """
    # 初始化历史记录
    history = {
        "sizes": [],        # 已评估的尺寸
        "values": [],        # 对应的置信度值
        "best_result": None, # 最佳检测结果
        "iterations": [],   # 迭代次数记录
        "orig_left": left_size, # 记录原始左边界
        "orig_right": right_size, # 记录原始右边界
        "config": {
            "unit_step": unit_step,
            "max_iter": max_iter,
            "mode": mode,
            "target_value": target_value
        }
    }

    # -------------------- 模式分支处理 --------------------
    if mode not in ["valid", "easy", "smart"]:
        mode = "easy"
    
    # 捕获所有模式调用中的异常
    logger.info(f"进入{mode}模式")
    try:
        if mode == "valid":
            result = _valid_mode(
                left_size=left_size,
                right_size=right_size,
                unit_step=unit_step,
                inference_func=inference_func,
                get_value_func=get_value_func,
                target_value=target_value,
                max_iter=max_iter,
                **kwargs
            )

        elif mode == "easy":
            result = _easy_mode(
                left_size=left_size,
                right_size=right_size,
                unit_step=unit_step,
                max_iter=max_iter,
                inference_func=inference_func,
                get_value_func=get_value_func,
                target_value=target_value,
                history=history,
                **kwargs
            )

        else: # mode == "smart"
            result = _smart_mode(
                left_size=left_size,
                right_size=right_size,
                unit_step=unit_step,
                max_iter=max_iter,
                inference_func=inference_func,
                get_value_func=get_value_func,
                target_value=target_value,
                history=history,
                **kwargs
            )

        # 校验返回值数量
        if len(result) != 4:
            logger.error(f"generic_segment_alg 返回值数量错误（预期4，实际{len(result)}）: {result}")
            raise ValueError(f"函数返回值数量异常: {len(result)}")
        
        return result
    
    except Exception as e:
        # 捕获并记录异常
        logger.error(f"generic_segment_alg 执行失败: {str(e)}")
        
        # 后备方案：尝试直接调用推理函数
        try:
            logger.warning("尝试后备方案：使用原始范围中值调用推理函数")
            mid_size = (left_size + right_size) // 2
            best_result = inference_func(size=mid_size, **kwargs)
            best_value = get_value_func("conf", data=best_result) if best_result else 0.0
            
            # 填充历史记录
            history["sizes"].append(mid_size)
            history["values"].append(best_value)
            history["best_result"] = best_result
            
            return best_result, mid_size, best_value, history
        except Exception as fallback_e:
            logger.error(f"后备方案失败: {fallback_e}")
            return None, None, 0.0, history
