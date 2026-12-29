import json
import logging

# logger = logging.getLogger("Logger_JsonUtils")
# logger.propagate = False
# logger.setLevel(logging.INFO)
# handler = logging.StreamHandler()
# formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# handler.setFormatter(formatter)
# logger.addHandler(handler)
# print(logger.getEffectiveLevel())
from ..utils.logger import logger
import numpy as np

RET_OK = 200
RET_INVALID_PARAMS = 400
RET_UNKNOWN_ERR = 500

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def to_json(data):
    jsonstr = json.dumps(data, cls=NumpyEncoder)
    return jsonstr

def hjh_success(data:dict, message:str = 'ok', return_str:bool = 1):
    ret = {}
    if('code' not in data):
        ret['code'] = RET_OK
        ret['data'] = data
        ret['message'] = message
    else:
        ret = data
    if(return_str):
        json = to_json(ret);
        return json
    else:
        return ret

def hjh_fail(data:dict, code, message:str, return_str:bool = 1):
    ret = {}
    if('code' not in data):
        ret['code'] = code
        ret['data'] = data
        ret['message'] = message
    else:
        ret = data
    if(return_str):
        json = to_json(ret);
        return json
    else:
        return ret
        
