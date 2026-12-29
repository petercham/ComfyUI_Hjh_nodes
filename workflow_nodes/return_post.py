import json
import requests

category_global = "HJH-Workflow 🪅/workflow"

class ReturnPost:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required":{
                "task_id":("INT",{}),
                "return_url":("STRING", {"default":""}),
                "data":("JSON", {}),
            },
            "optional": {
                "error":("JSON", {}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("DICT",)
    RETURN_NAMES = ("data",)
    OUTPUT_NODE = True
    FUNCTION = "return_post"

    CATEGORY = category_global

    def return_post(self, task_id, return_url, data, prompt, **kwargs):
        # print(prompt)
        data = json.loads(data)
        errors=[]
        for k, v in kwargs.items():
            if(v is not None):
                err = json.loads(v)
                errors.append(err)

        data = {
            "task_id":task_id,
            "data":data,
            "errors":errors,
        }
        requests.post(return_url,json=data)
        
        return { "ui": {"results":(data,), }, "result": (data,)}
        # return (data,error)
__all__ = [
    "ReturnPost",
]