import onnxruntime as ort
import onnx
import numpy as np
import cv2

import pickle
import os
import math
from types import SimpleNamespace
from skimage import transform as trans
import torch

from ..utils.common_utils import OpsResize, FormatImage, Sort
from ..utils.logger import logger
from .predictor import PredictorBase

# insightface moduels:
## scrfd: kps bbox scores | det_10g.onnx
## arcface: embedding | w600k_r50.onnx
## attribute: gender,age | genderage.onnx
## landmark: landmark2d_106, landmark3d_68, pose | 2d106det.onnx, 1k3d68.onnx
def get_inputs(session):
    inputs = session.get_inputs()
    input_names = []
    for inp in inputs:  
        input_names.append(inp.name)

    input_cfg = inputs[0]
    input_shape = input_cfg.shape
    input_size = tuple(input_shape[2:4][::-1])

    return input_names, input_size

def get_outputs(session):
    outputs = session.get_outputs()
    output_names = []
    for out in outputs:  
        output_names.append(out.name)

    output_shape = outputs[0].shape

    return output_names, output_shape

arcface_dst = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32)

def estimate_matrix_by_face_landmark_5(face_landmark_5, warp_template,):
	normed_warp_template = warp_template
	affine_matrix = cv2.estimateAffinePartial2D(face_landmark_5, normed_warp_template, method = cv2.RANSAC, ransacReprojThreshold = 100)[0]
	return affine_matrix

def warp_face_by_face_landmark_5(temp_vision_frame, face_landmark_5, warp_template, crop_size):
	affine_matrix = estimate_matrix_by_face_landmark_5(face_landmark_5, warp_template, )
	crop_vision_frame = cv2.warpAffine(temp_vision_frame, affine_matrix, crop_size, borderMode = cv2.BORDER_REPLICATE, flags = cv2.INTER_AREA)
	return crop_vision_frame, affine_matrix

def softmax(z):
    assert len(z.shape) == 2
    s = np.max(z, axis=1)
    s = s[:, np.newaxis] # necessary step to do broadcasting
    e_x = np.exp(z - s)
    div = np.sum(e_x, axis=1)
    div = div[:, np.newaxis] # dito
    return e_x / div

def distance2bbox(points, distance, max_shape=None):
    """Decode distance prediction to bounding box.

    Args:
        points (Tensor): Shape (n, 2), [x, y].
        distance (Tensor): Distance from the given point to 4
            boundaries (left, top, right, bottom).
        max_shape (tuple): Shape of the image.

    Returns:
        Tensor: Decoded bboxes.
    """
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    if max_shape is not None:
        x1 = x1.clamp(min=0, max=max_shape[1])
        y1 = y1.clamp(min=0, max=max_shape[0])
        x2 = x2.clamp(min=0, max=max_shape[1])
        y2 = y2.clamp(min=0, max=max_shape[0])
    return np.stack([x1, y1, x2, y2], axis=-1)

def distance2kps(points, distance, max_shape=None):
    """Decode distance prediction to bounding box.

    Args:
        points (Tensor): Shape (n, 2), [x, y].
        distance (Tensor): Distance from the given point to 4
            boundaries (left, top, right, bottom).
        max_shape (tuple): Shape of the image.

    Returns:
        Tensor: Decoded bboxes.
    """
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i%2] + distance[:, i]
        py = points[:, i%2+1] + distance[:, i+1]
        if max_shape is not None:
            px = px.clamp(min=0, max=max_shape[1])
            py = py.clamp(min=0, max=max_shape[0])
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)

class FaceDetection:
    options = {
        "nms_thresh":0.4,
        "det_thresh":0.5,
        "conf": 0.5,
        "valid": False,
        "faces_limit": 0,
        "sort":"original",
        "metric":"default",
    }
    
    class Result:
        def __init__(self, det, kps, limit=0, sort="original" ,is_tensor=False):
            self.return_tensor = is_tensor
            self.orig_det = det
            self.orig_kps = kps
            self.sort_method = sort
            self.limit = limit
            self.sort(self.sort_method)

            # self.init_data()
        
        # def init_data(self,):
        #     if self.sort_method == "original":
        #         self.det = self.orig_det.copy()
        #         self.kps = self.orig_kps.copy()
        #     else:

        @property
        def detections(self):
            return (torch.tensor(self.det) if self.return_tensor else self.det)[:self.limit] if self.length > 0 else None
        
        @property
        def bboxes(self):
            return (torch.tensor(self.det[:, :4]) if self.return_tensor else self.det[:, :4])[:self.limit] if self.length > 0 else None

        @property
        def scores(self):
            return (torch.tensor(self.det[:, 4]) if self.return_tensor else self.det[:, 4])[:self.limit] if self.length > 0 else None

        @property
        def kpss(self):
            return (torch.tensor(self.kps) if self.return_tensor else self.kps)[:self.limit] if self.length > 0 else None
        
        @property
        def length(self,):
            return min(self._limit, len(self.orig_det))
        
        @property
        def limit(self,):
            return self._limit

        @limit.setter
        def limit(self, value):
            self._limit = len(self.orig_det) if value == 0 else min(len(self.orig_det), value)

        def set_limit(self, limit):
            self.limit = limit

            return self

        def filter(self, conf=0.5):
            if self.length > 0:
                keep = self.orig_det[:, 4] > conf
                self.det = self.orig_det[keep]
                self.kps = self.orig_kps[keep]
                self.sort(self.sort_method)
            
            else:
                self.det = []
                self.kps= []

        def len(self,):
            return self.length
        
        def is_None(self,):
            return self.length == 0
        
        def to_face_list(self,):
            if self.length == 0:
                return []
            
            faces = []
            for i in range(self.length):
                face = {}
                face["detection"] = self.det[i] 
                face['bbox'] = self.det[i][:4]
                face['score'] = self.det[i][4]
                face['kps'] = self.kpss[i]
                faces.append(face)
            
            return faces
        
        def isTensor(self, is_tensor):
            self.return_tensor = is_tensor
        
        def sort(self, method="original"):
            if self.sort_method != method:
                self.sort_method = method

            if len(self.orig_det) == 0:
                self.det = []
                self.kps = []
                return self

            bboxes = self.orig_det[:, :4]
            scores = self.orig_det[:, 4]
            # PU-1（裁 A）：原 Sort.box 只存在于 common_utils 三引号死代码块，
            # 活体 Sort 无该方法。改用活体 Sort.get_indices 等价映射六个
            # method 分支（无 shape 时 exact 退化为原始面积，与死版一致），
            # 返回索引列表直接索引 orig_det/orig_kps，去掉尾逗号元组化错误。
            indices = Sort.get_indices(
                method,
                conf=scores if isinstance(scores, torch.Tensor) else torch.tensor(scores),
                box=bboxes if isinstance(bboxes, torch.Tensor) else torch.tensor(bboxes),
            )

            self.det = self.orig_det[indices]
            self.kps = self.orig_kps[indices]

            return self

        @classmethod
        def create_by_face_list(cls, faces, is_tensor=False):
            det=np.array([face['detection'] for face in faces])
            kps=np.array([face['kps'] for face in faces])

            return FaceDetection.Result(det, kps, is_tensor=is_tensor)

    def __init__(self, model_path=None, provider='CUDAExecutionProvider', device=0, retinaface=None):
        self.session = FaceDetection.load(model_path, provider, device, retinaface)
        self.input_names, self.input_size = get_inputs(self.session)
        self.output_names, self.output_shape = get_outputs(self.session)
        # self.options["input_size"] = self.input_size
        
        self.input_mean = 127.5
        self.input_std = 128.0

        self.center_cache = {}

        self.use_kps = False
        self._anchor_ratio = 1.0
        self._num_anchors = 1
        if len(self.output_names)==6:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
        elif len(self.output_names)==9:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
            self.use_kps = True
        elif len(self.output_names)==10:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
        elif len(self.output_names)==15:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
            self.use_kps = True

        logger.debug(f"face detector model loaded: input_names={self.input_names}, input_size={self.input_size}, output_names={self.output_names}")
    
    @classmethod
    def load(cls, model_path=None, provider='CUDAExecutionProvider', device=0, retinaface=None):
        
        if provider == "CUDAExecutionProvider":
            provider_options =[{'device_id': device}]
        else:
            provider_options = None

        if retinaface is None:
            session = ort.InferenceSession(
                model_path,
                providers=[provider], 
                provider_options=provider_options
            )
        else:
            session = retinaface.session
        
        return session
    
    def prepare(self, img,input_size=(512,512)):
        _, (h, w) = FormatImage.check_shape(img)
        logger.info(f"FaceDetection prepare image size: {w}x{h}, input size: {input_size}")
        iw,ih = input_size

        if (h,w) != (ih,iw):
            im_ratio = float(h) / w
            model_ratio = float(ih) / iw
            if im_ratio>model_ratio:
                new_height = ih
                new_width = int(new_height / im_ratio)
            else:
                new_width = iw
                new_height = int(new_width * im_ratio)

            det_scale = float(new_height) / h
            logger.info(f"FaceDetection resize image size: {new_width}x{new_height}")
            resized_img = OpsResize.just_resize(img, new_width, new_height)
            
        else:
            det_scale = 1.0
            resized_img = img
            new_width, new_height = w,h

        resized_img = FormatImage.to_np(resized_img, dst_shape_type="hwc", dtype=np.uint8)
        
        det_img = np.zeros( (ih, iw, 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized_img
        
        blob_img = cv2.dnn.blobFromImage(det_img, 1.0/self.input_std, (iw, ih), (self.input_mean, self.input_mean, self.input_mean),)
        
        return blob_img, det_scale

    def forward(self, blod_img, ):
        net_outs = self.session.run(self.output_names, {self.input_names[0]: blod_img})
        return net_outs
    
    def detect(self, img, input_size=(512,512), **options):
        self.options.update(options)

        blob, det_scale = self.prepare(img, input_size)

        net_outs = self.forward(blob)

        det, kps = self.post_process(img, input_size, det_scale, net_outs,)

        return FaceDetection.Result(det, kps, self.options["faces_limit"], self.options["sort"],)

    def format_scaled_size(self, input_size, target_size, side='long'):
        w,h = input_size

        n = max(h,w) if side=="long" else min(h,w)
        scale = target_size / n

        nw,nh = (int(w*scale), int(h*scale))
        
        return self.format_size(nw, nh)
    
    def nms(self, dets, thresh):
        x1 = dets[:, 0]
        y1 = dets[:, 1]
        x2 = dets[:, 2]
        y2 = dets[:, 3]
        scores = dets[:, 4]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= thresh)[0]
            order = order[inds + 1]

        return keep

    def post_process(self, orig_img, input_size, det_scale,net_outs,):
        scores_list = []
        bboxes_list = []
        kpss_list = []
        h,w = orig_img.shape[0:2]
        iw, ih, = input_size
        
        fmc = self.fmc
        for idx, stride in enumerate(self._feat_stride_fpn):
            scores = net_outs[idx]
            bbox_preds = net_outs[idx+fmc]
            bbox_preds = bbox_preds * stride
            if self.use_kps:
                kps_preds = net_outs[idx+fmc*2] * stride
            height = ih // stride
            width = iw // stride
            K = height * width
            key = (height, width, stride)
            if key in self.center_cache:
                anchor_centers = self.center_cache[key]
            else:
                anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)

                anchor_centers = (anchor_centers * stride).reshape( (-1, 2) )
                if self._num_anchors>1:
                    anchor_centers = np.stack([anchor_centers]*self._num_anchors, axis=1).reshape( (-1,2))
                if len(self.center_cache)<100:
                    self.center_cache[key] = anchor_centers

            pos_inds = np.where(scores>=self.options["det_thresh"])[0]
            bboxes = distance2bbox(anchor_centers, bbox_preds)
            pos_scores = scores[pos_inds]
            pos_bboxes = bboxes[pos_inds]
            scores_list.append(pos_scores)
            bboxes_list.append(pos_bboxes)

            if self.use_kps:
                kpss = distance2kps(anchor_centers, kps_preds)
                kpss = kpss.reshape( (kpss.shape[0], -1, 2) )
                pos_kpss = kpss[pos_inds]
                kpss_list.append(pos_kpss)

        scores = np.vstack(scores_list)
        scores_ravel = scores.ravel()
        order = scores_ravel.argsort()[::-1]
        bboxes = np.vstack(bboxes_list) / det_scale

        if self.use_kps:
            kpss = np.vstack(kpss_list) / det_scale

        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        keep = self.nms(pre_det, self.options["nms_thresh"])
        det = pre_det[keep, :]

        if self.use_kps:
            kpss = kpss[order,:,:]
            kpss = kpss[keep,:,:]
        else:
            kpss = None

        area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
        img_center = h // 2, w // 2
        offsets = np.vstack([
            (det[:, 0] + det[:, 2]) / 2 - img_center[1],
            (det[:, 1] + det[:, 3]) / 2 - img_center[0]
        ])
        offset_dist_squared = np.sum(np.power(offsets, 2.0), 0)
        if self.options["metric"] == 'max':
            values = area
        else:
            values = area - offset_dist_squared * 2.0  # some extra weight on the centering

        bindex = np.argsort(values)[::-1]  # some extra weight on the centering
        
        if det.shape[0] > 99:
            bindex = bindex[0:99]
        
        det = det[bindex, :]

        if kpss is not None:
            kpss = kpss[bindex, :]
        
        return det, kpss
    
    def prepare_inputs(self, target_image, ):
        target_image_np = target_image.clone().numpy()
        if target_image_np.shape.__len__() == 3:
            b,h,w = target_image_np.shape[0:3]
        else:
            h,w = target_image_np.shape[0:2]

        return target_image_np, self.format_size(w,h)

    def format_size(self, width, height):
        width = (width+32-1) // 32 * 32
        height = (height+32-1) // 32 * 32

        return width, height

class FaceRecognition(PredictorBase):
    """PU-5：原地子类化 PredictorBase（direct 态，辅助输入 kps/kpss）。

    节点路径钉死 ``prepare_inputs`` + ``m2o_predict``（单脸 ``predict``
    亦保留），不走基类 ``get()``：direct 分支会把结果包成列表且吞异常，
    且 ``_collect_source_attributes`` 会对已归一的 float32(0-1) numpy
    再做格式检查，与节点契约（裸 ndarray、异常上抛）冲突。故
    ``predict_mode="direct"`` 只作 ``_predict(img, kps)`` 签名对齐声明，
    跳过 ``_format_source`` 保住现状数值契约。
    """

    predict_mode = "direct"
    predict_config = {
        "source": {
            "type": "image",
            "format": "bhwc",  # direct 模式不经 _format_source，声明面仅登记
            "dtype": None,
        },
        "default_parameters": {},
        "result_type": None,
        "result_attributes": None,  # embedding ndarray 非结构型，不建访问器
        "result_keys": None,
    }
    PARAM_MAP = {}
    RESULT_MAP = {}  # embedding 直通，不补映射
    AUX_INPUTS = ("kps", "kpss")  # 上游检测给定的 5 点关键点，不入 default_parameters

    def __init__(self, model_path=None, provider='CUDAExecutionProvider', device=0, insightface_recognition=None):
        super().__init__()
        self.session, onnx_model = self._load(model_path, provider, device, insightface_recognition)

        self.input_names, self.input_size = get_inputs(self.session)
        self.output_names, self.output_shape = get_outputs(self.session)

        find_sub = False
        find_mul = False

        if insightface_recognition is None:
            graph = onnx_model.graph
            for nid, node in enumerate(graph.node[:8]):
                if node.name.startswith('Sub') or node.name.startswith('_minus'):
                    find_sub = True
                if node.name.startswith('Mul') or node.name.startswith('_mul'):
                    find_mul = True

            if find_sub and find_mul:
                self.input_mean = 0.0
                self.input_std = 1.0
            else:
                self.input_mean = 127.5
                self.input_std = 127.5
        else:
            self.input_mean = insightface_recognition.input_mean
            self.input_std = insightface_recognition.input_std

        logger.debug(f"face embedding model loaded: input_names={self.input_names}, input_size={self.input_size}, output_names={self.output_names}, input_mean={self.input_mean}, input_std={self.input_std}")

    def _load(self, model_path=None, provider='CUDAExecutionProvider', device=0, insightface_recognition=None):
        """PU-5：基类加载钩子，委托既有 classmethod ``load`` 构建会话。

        报错口径不变：``InferenceSession`` 的原始异常直通，不新增包装。
        """
        return type(self).load(model_path, provider, device, insightface_recognition)

    @classmethod
    def load(cls, model_path=None, provider='CUDAExecutionProvider', device=0, insightface_recognition=None):

        if provider == "CUDAExecutionProvider":
            provider_options =[{'device_id': device}]
        else:
            provider_options = None

        if insightface_recognition is None:
            session = ort.InferenceSession(
                model_path,
                providers=[provider], 
                provider_options=provider_options
            )
        else:
            session = insightface_recognition.session

        return session, onnx.load(model_path) if insightface_recognition is None else None

    def prepare(self, img, kps):
        cropped_img, affine_matrix = warp_face_by_face_landmark_5(img, kps, arcface_dst, self.input_size)
        cropped_img = (cropped_img * 255.0).clip(0, 255)
        # logger.debug("****cropped_img.shape", cropped_img.shape)
        blob = cv2.dnn.blobFromImages([cropped_img], 1.0 / self.input_std, self.input_size, (self.input_mean, self.input_mean, self.input_mean),)

        return blob

    def predict(self, img, kps):
        # PU-5：兼容入口委托 _predict，节点路径语义不变（独立入口，非基类 get()）。
        return self._predict(img, kps)

    def _predict(self, img, kps):

        blob = self.prepare(img, kps)

        net_outs = self.session.run(self.output_names, {self.input_names[0]: blob})[0]

        embedding = net_outs.flatten()

        return embedding

    def m2o_predict(self, img, kpss):
        embeddings = []
        for kps in kpss:
            embedding = self.predict(img, kps)
            # logger.debug("****embedding", embedding.shape,)
            embeddings.append(embedding)

        return embeddings

    def prepare_inputs(self, target_image, kps):
        target_image_np = target_image.clone().numpy()
        kps_np = kps.clone().numpy()

        return target_image_np, kps_np


def trans_points2d(pts, M):
    new_pts = np.zeros(shape=pts.shape, dtype=np.float32)
    for i in range(pts.shape[0]):
        pt = pts[i]
        new_pt = np.array([pt[0], pt[1], 1.], dtype=np.float32)
        new_pt = np.dot(M, new_pt)
        #logger.debug('new_pt', new_pt.shape, new_pt)
        new_pts[i] = new_pt[0:2]

    return new_pts

def trans_points3d(pts, M):
    scale = np.sqrt(M[0][0] * M[0][0] + M[0][1] * M[0][1])
    #logger.debug(scale)
    new_pts = np.zeros(shape=pts.shape, dtype=np.float32)
    for i in range(pts.shape[0]):
        pt = pts[i]
        new_pt = np.array([pt[0], pt[1], 1.], dtype=np.float32)
        new_pt = np.dot(M, new_pt)
        #logger.debug('new_pt', new_pt.shape, new_pt)
        new_pts[i][0:2] = new_pt[0:2]
        new_pts[i][2] = pts[i][2] * scale

    return new_pts

def trans_points(pts, M):
    if pts.shape[1] == 2:
        return trans_points2d(pts, M)
    else:
        return trans_points3d(pts, M)

def estimate_affine_matrix_3d23d(X, Y):
    ''' Using least-squares solution 
    Args:
        X: [n, 3]. 3d points(fixed)
        Y: [n, 3]. corresponding 3d points(moving). Y = PX
    Returns:
        P_Affine: (3, 4). Affine camera matrix (the third row is [0, 0, 0, 1]).
    '''
    X_homo = np.hstack((X, np.ones([X.shape[0],1]))) #n x 4
    P = np.linalg.lstsq(X_homo, Y)[0].T # Affine matrix. 3 x 4
    return P

def P2sRt(P):
    ''' decompositing camera matrix P
    Args: 
        P: (3, 4). Affine Camera Matrix.
    Returns:
        s: scale factor.
        R: (3, 3). rotation matrix.
        t: (3,). translation. 
    '''
    t = P[:, 3]
    R1 = P[0:1, :3]
    R2 = P[1:2, :3]
    s = (np.linalg.norm(R1) + np.linalg.norm(R2))/2.0
    r1 = R1/np.linalg.norm(R1)
    r2 = R2/np.linalg.norm(R2)
    r3 = np.cross(r1, r2)

    R = np.concatenate((r1, r2, r3), 0)
    return s, R, t

def matrix2angle(R):
    ''' get three Euler angles from Rotation Matrix
    Args:
        R: (3,3). rotation matrix
    Returns:
        x: pitch
        y: yaw
        z: roll
    '''
    sy = math.sqrt(R[0,0] * R[0,0] +  R[1,0] * R[1,0])

    singular = sy < 1e-6

    if  not singular :
        x = math.atan2(R[2,1] , R[2,2])
        y = math.atan2(-R[2,0], sy)
        z = math.atan2(R[1,0], R[0,0])
    else :
        x = math.atan2(-R[1,2], R[1,1])
        y = math.atan2(-R[2,0], sy)
        z = 0

    # rx, ry, rz = np.rad2deg(x), np.rad2deg(y), np.rad2deg(z)
    rx, ry, rz = x*180/np.pi, y*180/np.pi, z*180/np.pi
    return rx, ry, rz

def transform_crop_face_by_center(data, center, output_size, scale, rotation):
    scale_ratio = scale
    rot = float(rotation) * np.pi / 180.0
    t1 = trans.SimilarityTransform(scale=scale_ratio)
    cx = center[0] * scale_ratio
    cy = center[1] * scale_ratio
    t2 = trans.SimilarityTransform(translation=(-1 * cx, -1 * cy))
    t3 = trans.SimilarityTransform(rotation=rot)
    t4 = trans.SimilarityTransform(translation=(output_size / 2, output_size / 2))
    t = t1 + t2 + t3 + t4
    M = t.params[0:2]
    cropped = cv2.warpAffine(data,M, (output_size, output_size), borderValue=0.0)

    return cropped, M

class FaceLandmark(PredictorBase):
    """PU-5：原地子类化 PredictorBase（direct 态，辅助输入 bbox/bboxes）。

    节点路径钉死 ``prepare_inputs`` + ``m2o_predict``（单脸 ``predict``
    亦保留），不走基类 ``get()``：direct 分支会把结果包成列表且吞异常，
    且 ``_collect_source_attributes`` 会对已归一的 float32(0-1) numpy
    再做格式检查，与节点契约（裸二元组、异常上抛）冲突。故
    ``predict_mode="direct"`` 只作 ``_predict(img, bbox)`` 签名对齐声明，
    跳过 ``_format_source`` 保住现状数值契约。
    """

    predict_mode = "direct"
    predict_config = {
        "source": {
            "type": "image",
            "format": "bhwc",  # direct 模式不经 _format_source，声明面仅登记
            "dtype": None,
        },
        "default_parameters": {},
        "result_type": None,
        "result_attributes": None,  # (pred, pose) 非结构型，不建访问器
        "result_keys": None,
    }
    PARAM_MAP = {}
    RESULT_MAP = {}  # landmark 直通，不补映射
    AUX_INPUTS = ("bbox", "bboxes")  # 上游检测给定的框，不入 default_parameters

    def __init__(self, model_path=None, provider='CUDAExecutionProvider', device=0, insightface_landmark=None):
        super().__init__()
        self.session, onnx_model = self._load(model_path, provider, device, insightface_landmark)

        self.input_names, self.input_size = get_inputs(self.session)
        self.output_names, self.output_shape = get_outputs(self.session)

        find_sub = False
        find_mul = False 

        if insightface_landmark is None:
            graph = onnx_model.graph
            for nid, node in enumerate(graph.node[:8]):
                #logger.debug(nid, node.name)
                if node.name.startswith('Sub') or node.name.startswith('_minus'):
                    find_sub = True
                if node.name.startswith('Mul') or node.name.startswith('_mul'):
                    find_mul = True
                if nid<3 and node.name=='bn_data':
                    find_sub = True
                    find_mul = True

            if find_sub and find_mul:
                self.input_mean = 0.0
                self.input_std = 1.0
            else:
                self.input_mean = 127.5
                self.input_std = 127.5
        else:
            self.input_mean = insightface_landmark.input_mean
            self.input_std = insightface_landmark.input_std

        self.require_pose = False
        # logger.debug('init output_shape:', self.output_shape)
        if self.output_shape[1]==3309:
            self.lmk_dim = 3
            self.lmk_num = 68
            self.mean_lmk = self.get_pkl(os.path.dirname(model_path)) if insightface_landmark is None else insightface_landmark.mean_lmk
            self.require_pose = True
        else:
            self.lmk_dim = 2
            self.lmk_num = self.output_shape[1]//self.lmk_dim
        # logger.debug(f"face landmark model loaded", self.input_names, self.input_size, self.output_names, self.input_mean, self.input_std)

    def _load(self, model_path=None, provider='CUDAExecutionProvider', device=0, insightface_landmark=None):
        """PU-5：基类加载钩子，委托本类 classmethod ``load`` 构建会话。

        审签必改点 3 处置 (a)：原 ``__init__`` 错调 ``FaceRecognition.load``
        而本类自有 ``load`` 为死代码，现改为委托本类 ``load``，切断跨类
        耦合（两方法体除参数名外功能等价，由双路径对拍兜底）。报错口径
        不变：``InferenceSession`` 的原始异常直通，不新增包装。
        """
        return type(self).load(model_path, provider, device, insightface_landmark)

    @classmethod
    def load(cls, model_path=None, provider='CUDAExecutionProvider', device=0, insightface_landmark=None):

        if provider == "CUDAExecutionProvider":
            provider_options =[{'device_id': device}]
        else:
            provider_options = None

        if insightface_landmark is None:
            session = ort.InferenceSession(
                model_path,
                providers=[provider],
                provider_options=provider_options
            )
        else:
            session = insightface_landmark.session

        return session, onnx.load(model_path) if insightface_landmark is None else None

    def prepare(self, img, bbox):

        w, h = (bbox[2] - bbox[0]), (bbox[3] - bbox[1])
        center = (bbox[2] + bbox[0]) / 2, (bbox[3] + bbox[1]) / 2
        rotate = 0
        _scale = self.input_size[0]  / (max(w, h)*1.5)
        img = (img * 255.0).clip(0, 255)

        cropped_img, affine_matrix = transform_crop_face_by_center(img, center, self.input_size[0], _scale, rotate)
        ch,cw = cropped_img.shape[:2]

        blob = cv2.dnn.blobFromImage(cropped_img, 1.0/self.input_std, (cw, ch), (self.input_mean, self.input_mean, self.input_mean))

        return blob, affine_matrix

    def predict(self, img, bbox):
        # PU-5：兼容入口委托 _predict，节点路径语义不变（独立入口，非基类 get()）。
        return self._predict(img, bbox)

    def _predict(self, img, bbox):
        blob, M = self.prepare(img, bbox)
        pred = self.session.run(self.output_names, {self.input_names[0] : blob})[0][0]

        if pred.shape[0] >= 3000:
            pred = pred.reshape((-1, 3))
        else:
            pred = pred.reshape((-1, 2))

        if self.lmk_num < pred.shape[0]:
            pred = pred[self.lmk_num*-1:,:]

        pred[:, 0:2] += 1
        pred[:, 0:2] *= (self.input_size[0] // 2)
        if pred.shape[1] == 3:
            pred[:, 2] *= (self.input_size[0] // 2)

        IM = cv2.invertAffineTransform(M)
        pred = trans_points(pred, IM)

        if self.require_pose:
            P = estimate_affine_matrix_3d23d(self.mean_lmk, pred)
            s, R, t = P2sRt(P)
            rx, ry, rz = matrix2angle(R)
            pose = np.array( [rx, ry, rz], dtype=np.float32 )
        else:
            pose = None

        #pose: pitch, yaw, roll
        return pred, pose, 

    def m2o_predict(self, img, bboxes):
        pred_list = []
        pose_list = []

        for bbox in bboxes:
            pred, pose  = self.predict(img, bbox)
            pred_list.append(pred)
            if pose is not None:
                pose_list.append(pose)

        return pred_list, pose_list if len(pose_list)>0 else None

    def get_pkl(self, model_dir):
        file_path = os.path.join(model_dir,"meanshape_68.pkl")
        with open(file_path, 'rb') as f:
            obj = pickle.load(f)

        return obj


    def prepare_inputs(self, target_image, bbox):
        target_image_np = target_image.clone().numpy()
        bbox_np = bbox

        if isinstance(bbox, torch.Tensor):
            bbox_np = bbox.clone().numpy()

        if isinstance(bbox, list):
            bbox_np = np.array(bbox)

        return target_image_np, bbox_np

class FaceDetectionAdvanced(PredictorBase):
    """独立入口冻结（PU-1）：本类不走 PredictorBase 的 get()/_predict_process
    流水线（无 predict_config、不调 _init_accessor）；节点直接经
    ``session.prepare_inputs`` + ``predict()`` 调用，收编评估待 PU-5。
    """

    def __init__(self, model_path=None, provider="CPUExecutionProvider", device=0, **kwargs):
        # 继承父类的初始化方法（基类 __init__ 无参，provider/device 须在此显式接住，
        # 工厂 model_nodes.py:138 按位置传入、:140 以 det_instance 关键字传入）。
        super().__init__()
        self.name = "Face Detection Advanced"
        self.device = device
        det_instance = kwargs.pop("det_instance", None)
        if det_instance is not None:
            if model_path is not None:
                raise ValueError("FaceDetectionAdvanced: model_path 与 det_instance 不可同时指定")
            if not hasattr(det_instance, "detect"):
                raise TypeError("FaceDetectionAdvanced: det_instance 须为内层 FaceDetection 实例")
            self.session = det_instance
        elif model_path is not None:
            self.session = self._load(model_path, provider=provider, device=device, **kwargs)
        else:
            raise ValueError("FaceDetectionAdvanced 需要 model_path 或 det_instance 之一")

    def _load(self, model_path, **kwargs):
        # 参数预处理
        provider = kwargs.pop("provider", "CPUExecutionProvider")
        raw_device = kwargs.get("device", 0)
        device_id = max(0, int(raw_device)) if raw_device is not None else 0  # 无 CUDA 时工厂传 None

        # 统一执行提供者配置
        provider_config = []
        if provider == "CUDAExecutionProvider":
            provider_config = [{
                "device_id": device_id
            }]
        elif provider == "CPUExecutionProvider":
            device_id = 0  # CPU无需设备号

        # 直接创建会话（仅 CUDA 需 provider_options，CPU 传空列表会触发 ORT 长度校验回退警告）
        try:
            session_kwargs = {"provider_options": provider_config} if provider_config else {}
            session = ort.InferenceSession(
                model_path,
                providers=[provider],
                **session_kwargs
            )
        except Exception as e:
            # 异常处理可扩展为分级错误提示
            raise RuntimeError(f"初始化失败: {str(e)}") from e

        # 复用内层 FaceDetection 的 retinaface 复用通道：以持有 .session 的
        # 轻量载体传入，load() 直接采用既有 ORT 会话，不二次建会话。
        return FaceDetection(retinaface=SimpleNamespace(session=session))

    def _predict(self, img, **options):
        input_size = options.pop("imgsz")
        img = FormatImage.to_np(img, dst_shape_type='bchw', dtype=np.uint8)
        logger.info(f"Formated image shape: {img.shape}, dtype: {img.dtype}")
        res = self.session.detect(img, (input_size,input_size), **options)
        self.results = res.to_face_list() if not res.is_None() else None

        return self.results

    @staticmethod
    def _size_grid(min_size, max_size, step):
        sizes = list(range(min_size, max_size + 1, step))
        if not sizes or sizes[-1] != max_size:
            sizes.append(max_size)
        return sizes

    def _detect_at_size(self, source, size, **options):
        """固定方形画布边长 size 调用内层 detect，返回 (face_list, max_conf)。"""
        res = self.session.detect(source, (size, size), **options)
        if res is None or res.is_None():
            return [], 0.0
        det = np.asarray(res.det)
        if det.ndim != 2 or det.shape[0] == 0 or det.shape[1] < 5 or res.length == 0:
            return res.to_face_list(), 0.0
        return res.to_face_list(), float(np.max(det[:res.length, 4]))

    def full_size_alg(self, source, min_size, max_size, target_conf, **options):
        """FSP 全尺寸探测：min_size→max_size 步进 32 逐尺寸检测，取最高置信度；
        达到 target_conf 即提前返回。返回 (face_list, max_conf, best_size)。"""
        if max_size < min_size:
            max_size = min_size
        best_results, best_conf, best_size = [], 0.0, min_size
        for size in self._size_grid(min_size, max_size, 32):
            results, conf = self._detect_at_size(source, size, **options)
            if conf > best_conf:
                best_results, best_conf, best_size = results, conf, size
            if conf >= target_conf:
                break
        return best_results, best_conf, best_size

    def segm_size_alg(self, source, min_size, max_size, target_conf, **options):
        """SSP 分段探测：先步进 128 粗扫定位最优粗尺寸，再在相邻粗尺寸区间
        内步进 32 精搜；任一阶段达到 target_conf 即提前返回。
        返回 (face_list, max_conf, best_size)。"""
        if max_size < min_size:
            max_size = min_size
        tried = set()
        best_results, best_conf, best_size = [], 0.0, min_size

        def probe(size):
            nonlocal best_results, best_conf, best_size
            if size in tried:
                return False
            tried.add(size)
            results, conf = self._detect_at_size(source, size, **options)
            if conf > best_conf:
                best_results, best_conf, best_size = results, conf, size
            return conf >= target_conf

        coarse_sizes = self._size_grid(min_size, max_size, 128)
        for size in coarse_sizes:
            if probe(size):
                return best_results, best_conf, best_size

        # 精搜：以粗扫最优尺寸为中心，扫其前后相邻粗尺寸之间的 32 网格
        coarse_idx = coarse_sizes.index(best_size) if best_size in coarse_sizes else 0
        lo = coarse_sizes[coarse_idx - 1] if coarse_idx > 0 else min_size
        hi = coarse_sizes[coarse_idx + 1] if coarse_idx + 1 < len(coarse_sizes) else max_size
        for size in self._size_grid(min_size, max_size, 32):
            if lo <= size <= hi and probe(size):
                break
        return best_results, best_conf, best_size

    def predict(self, source, **options):
        h, w = source.shape[:2]

        w_256,h_256 = self.session.format_scaled_size((w, h), 256, "short")
        h_formated, w_formated = self.session.format_size(w, h)

        if min(w, h) > 1280:
            min_size = min(w_256, h_256)
            max_size = min(max(h_formated, w_formated), 3328)  # 取长边和 3840 的较小值作为 size 上限
        else:
            min_size = min(h_formated, w_formated, 256)
            max_size = max(h_formated, w_formated)  # 长边向上取整到 32 的整倍数

        # 初始化目标置信度
        target_conf = options.get('conf', 0.75)  # 获取置信度阈值，默认为0.75# 初始化FaceAnalysis对象，可以指定模型名称，这里使用默认的模型

        valid = options.pop('valid', False)  # 验证模式开关
        if valid:
            # 使用【全尺寸探测器】全程测试每个 size 上对目标预测的效果，并返回达标或最佳目标。
            mode = 'FSP'
            results, max_conf, best_size = self.full_size_alg(source, min_size, max_size, target_conf, **options)
        else:
            # 使用【分段探测器】通过对目标低频、高频分布特征，快速分区找到达标或最佳目标。
            mode = 'SSP'
            results, max_conf, best_size = self.segm_size_alg(source, min_size, max_size, target_conf, **options)

        # 如果预测结束仍未找到达标结果，打印提示信息并返回最佳的结果
        if max_conf < target_conf:
            logger.info(f"{self.name} as {mode} mode, No acceptable results found. Highest confidence: {max_conf:.2f} at size={best_size}.")

        return results
    
    result_attr = {
        'is_dict': True,
        'custom_map':{
            'box':'bbox',
            'conf':'score',
            'kps':'kps',
        },
        'detection': np.ndarray,  # (n,5) 形状的 numpy 数组，[x1, y1, x2, y2, det_score]
        'bbox': np.ndarray,  # (n,4)  形状的 numpy 数组，[x1, y1, x2, y2]
        'score': float,  # (n,) 形状的 numpy 置信度
        'kps': np.ndarray,  # (n,5,2) 形状的 numpy 数组 [xy,xy,xy,xy,xy]
    }