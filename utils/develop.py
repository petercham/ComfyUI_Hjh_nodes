import torch
import numpy as np
import inspect
import json
import logging
from typing import Any, Dict, Union, List, Tuple, Set

logger = logging.getLogger(__name__)

class ObjectInspector:
    """通用的Python对象解析器，不依赖任何UI框架"""
    
    def __init__(self, structure_mode=False, max_depth=2):
        """
        初始化对象解析器
        
        Args:
            structure_mode (bool): 是否启用简洁结构模式
            max_depth (int): 解析的最大递归深度
        """
        self.structure_mode = structure_mode
        self.max_depth = max_depth
    
    def inspect(self, obj: Any) -> str:
        """
        主入口方法，解析对象并返回JSON字符串
        
        Args:
            obj: 需要解析的对象
            
        Returns:
            JSON格式的字符串表示
        """
        if self.structure_mode:
            # 结构模式：生成简洁的结构描述
            inspected_obj = self.parse_structure(obj)
            return json.dumps(inspected_obj, default=str, ensure_ascii=False)
        else:
            # 详细模式：详细解析对象
            inspected_obj = self.parse_any(obj)
            posted_obj = self.post_process_dict(inspected_obj)
            return json.dumps(posted_obj, default=str, ensure_ascii=False)

    # ==================== 结构模式解析方法 ====================
    
    def parse_structure(self, obj, depth=0, seen=None) -> Union[str, Dict]:
        """解析对象的结构（类型和形状信息）"""
        if seen is None:
            seen = set()
        obj_id = id(obj)
        
        # 处理循环引用
        if obj_id in seen:
            return f"circular_ref@{hex(obj_id)}"
        seen.add(obj_id)
        
        # 检查递归深度
        if depth >= self.max_depth:
            return self._get_type_string(obj)
        
        # 1. 处理可调用对象
        if callable(obj):
            return self._parse_callable_structure(obj)
        
        # 2. 处理张量/数组
        if isinstance(obj, (np.ndarray, torch.Tensor)):
            return self._parse_tensor_structure(obj)
        
        # 3. 处理容器类型
        if isinstance(obj, list):
            if obj:
                elem_type = self.parse_structure(obj[0], depth+1, seen)
                return {"list": elem_type}
            return "list"
        
        if isinstance(obj, tuple):
            if obj:
                elem_types = [self.parse_structure(x, depth+1, seen) for x in obj]
                return {"tuple": elem_types}
            return "tuple"
        
        if isinstance(obj, dict):
            if obj:
                return {
                    "dict": {
                        k: self.parse_structure(v, depth+1, seen)
                        for k, v in obj.items()
                    }
                }
            return "dict"
        
        # 4. 处理自定义对象
        if hasattr(obj, '__dict__'):
            return self._parse_object_structure(obj, depth, seen)
        
        # 5. 其他类型
        return self._get_type_string(obj)
    
    def _parse_callable_structure(self, func) -> Dict:
        """解析可调用对象的结构"""
        try:
            signature = str(inspect.signature(func))
            return {"callable": signature}
        except (ValueError, TypeError):
            return {"callable": "unknown_signature"}
    
    def _parse_tensor_structure(self, data) -> Dict:
        """解析张量/数组的结构"""
        if isinstance(data, np.ndarray):
            dtype = data.dtype.type.__name__
            return {"np.array": {"dtype": dtype, "shape": data.shape}}
        
        if isinstance(data, torch.Tensor):
            dtype = str(data.dtype).split('.')[-1]
            return {"torch.Tensor": {"dtype": dtype, "shape": tuple(data.shape)}}
        
        return {"unknown_tensor": type(data).__name__}
    
    def _parse_object_structure(self, obj, depth, seen) -> Dict:
        """解析自定义对象的结构"""
        # 特殊处理PyTorch模块
        if isinstance(obj, torch.nn.Module):
            return self._parse_torch_module_structure(obj, depth, seen)
        
        # 普通对象处理
        attrs = {}
        for attr in dir(obj):
            if attr.startswith('_'):  # 跳过私有属性
                continue
            try:
                value = getattr(obj, attr)
                attrs[attr] = self.parse_structure(value, depth+1, seen)
            except Exception as e:
                attrs[attr] = f"error: {str(e)}"
        
        return {type(obj).__name__: attrs}
    
    def _parse_torch_module_structure(self, module, depth, seen) -> Dict:
        """解析PyTorch模块的结构"""
        # 判断是否为原生Torch模块
        is_native = module.__class__.__module__.startswith("torch.")
        module_type = f"torch.{module.__class__.__name__}" if is_native else f"custom.{module.__class__.__name__}"
        
        # 获取参数信息
        params = {}
        for name, param in module.named_parameters(recurse=False):
            params[name] = {
                "dtype": str(param.dtype),
                "shape": tuple(param.shape),
                "device": str(param.device)
            }
        
        # 递归解析子模块
        children = {}
        for name, child in module.named_children():
            children[name] = self.parse_structure(child, depth+1, seen)
        
        return {
            module_type: {
                "parameters": params,
                "children": children
            }
        }
    
    def _get_type_string(self, obj) -> str:
        """获取对象的类型字符串"""
        if isinstance(obj, (int, float, str, bool, type(None))):
            return type(obj).__name__
        return type(obj).__name__

    # ==================== 详细模式解析方法 ====================
    
    def parse_any(self, obj, seen=None):
        """统一解析入口，使用seen参数跟踪已处理对象"""
        if seen is None:
            seen = set()
        obj_id = id(obj)

        # 提前返回条件放到最前面
        if obj_id in seen:
            return {f"$ref_0x{obj_id:x}": "circular_reference"}

        # 创建新的seen集合给当前对象及其子元素使用
        new_seen = seen.copy()
        new_seen.add(obj_id)

        # 1. 优先处理张量/数组
        if isinstance(obj, (np.ndarray, torch.Tensor)):
            return self.parse_tensor(obj)

        # 2. 处理容器类型
        if isinstance(obj, (list, tuple)):
            return [self.parse_any(item, new_seen) for item in obj]

        if isinstance(obj, dict):
            return {k: self.parse_any(v, new_seen) for k, v in obj.items()}

        # 3. 处理函数对象
        if callable(obj):
            return self.parse_callable(obj, new_seen)

        # 4. 处理自定义对象（非张量，非函数）
        if hasattr(obj, '__dict__'):
            return self.parse_custom(obj, new_seen)

        # 5. 其他类型保持原样
        return obj

    def parse_tensor(self, data):
        """解析张量和数组对象"""
        # 1. 记录数据基础类型
        base_type = type(data).__name__

        # 2. 转换张量为numpy格式
        if isinstance(data, torch.Tensor):
            data_np = data.detach().cpu().numpy()
        else:
            data_np = data

        # 3. 如果 data_np 是 1D 或 2D 数组，则每维度最多显示头尾3个元素，中间部分用省略号表示
        def recursive_truncate(arr, max_show=3):
            """递归处理多维数组"""
            if arr.ndim == 0:
                # 标量处理
                return float(arr) if arr.dtype == np.float32 else int(arr)
            
            if arr.ndim == 1:
                # 一维数组处理
                if len(arr) > max_show * 2:
                    return (
                        [recursive_truncate(x) for x in arr[:max_show]] +
                        ['...'] +
                        [recursive_truncate(x) for x in arr[-max_show:]]
                    )
                else:
                    return [recursive_truncate(x) for x in arr]
            else:
                # 多维数组处理
                return [recursive_truncate(sub_arr, max_show) for sub_arr in arr]

        truncated_data = recursive_truncate(data_np) if data_np.ndim in [1, 2] else data_np

        return {
            "type": base_type,
            "value": repr(truncated_data),
            "dtype": str(data.dtype), 
            "shape": data.shape
        }

    def parse_callable(self, func, seen):
        """解析可调用对象"""
        # 获取前缀和详细信息
        prefix = self.get_obj_prefix(func)
        if prefix in ["Obj"]:
            return self.parse_custom(func, seen)
        if prefix in ["Torch"]:
            return self.parse_torch_module(func, seen)

        func_name = self.get_callable_name(func)
        module_name = getattr(func, "__module__", "unknown")

        # 构建信息字典
        return {
            "callable_type": f"{prefix}.{func_name}",
            "module": module_name,
            "address": f"0x{id(func):x}",
            "signature": str(inspect.signature(func)) if inspect.isfunction(func) else None
        }

    def get_callable_name(self, obj):
        """获取可调用对象的准确名称"""
        if inspect.isfunction(obj):
            return obj.__name__
        if inspect.ismethod(obj):
            return obj.__func__.__name__
        if inspect.isclass(obj):
            return obj.__name__
        return type(obj).__name__

    def get_obj_prefix(self, obj):
        """获取对象类型前缀"""
        if isinstance(obj, torch.nn.Module):
            return "Torch"
        if inspect.isfunction(obj):
            return "Func"
        if inspect.ismethod(obj):
            return "Meth"
        if inspect.isclass(obj):
            return "Cls"
        if hasattr(obj, '__dict__') and not isinstance(obj, type):
            return "Obj"
        return "Ins"

    def parse_custom(self, obj, seen):
        """解析自定义对象"""
        # 检测是否继承自Torch模块
        if isinstance(obj, torch.nn.Module):
            return self.parse_torch_module(obj, seen)

        # 普通自定义对象处理
        return {
            "custom_type": obj.__class__.__name__,
            "attributes": {
                k: self.parse_any(v, seen) 
                for k, v in vars(obj).items()
                if not k.startswith('_')
            }
        }

    def parse_torch_module(self, module, seen):
        """解析PyTorch模块"""
        # 判断是否为原生Torch模块
        is_native = module.__class__.__module__.startswith("torch.")
        type_prefix = "Torch" if is_native else "ext.Torch"

        module_dict = {}
        # 如果有参数，则解析参数
        if self.get_layer_params(module):
            module_dict = {
                "parameters": self.get_layer_params(module),
            }

        # 递归解析子模块
        children = {}
        for name, child in module.named_children():
            children[name] = self.parse_any(child, seen)
        
        if children:
            module_dict["children"] = children

        return {
            "module_type": f"{type_prefix}.{module.__class__.__name__}",
            **module_dict
        }

    def get_layer_params(self, layer):
        """获取层的参数信息"""
        params = {}
        for name, param in layer.named_parameters(recurse=False):
            params[name] = {
                "dtype": str(param.dtype),
                "shape": tuple(param.shape),
                "device": str(param.device)
            }
        return params
    
    def post_process_dict(self, data):
        """后处理字典，防止过大数据结构"""
        if isinstance(data, dict):
            processed_data = {}
            for key, value in data.items():
                # 特殊处理大张量参数
                if key in ["weight", "bias", "scale", "latent", "pos_embed", "logit_scale"]:
                    processed_data[key] = f"<{type(value).__name__} shape={getattr(value, 'shape', '')}>"
                # 处理过大容器
                elif isinstance(value, (dict, list, tuple, set, frozenset)) and len(value) >= 100:
                    container_type = type(value).__name__
                    processed_data[key] = f"<{container_type} len={len(value)}>"
                else:
                    processed_data[key] = self.post_process_dict(value)
            return processed_data
        elif isinstance(data, list):
            return [self.post_process_dict(item) for item in data]
        else:
            return data


# ==================== ComfyUI 节点实现 ====================