from flask import request, jsonify, make_response
from flask_restx import Resource, Api, Namespace, fields
import numpy as np
import pandas as pd
import os
import os.path as path
from PIL import Image
import requests
from HCVClassifier.Classifier import Classifier
import uuid

DEL = "="*50
ENT = "\n"*3
COUNT = 0

print(DEL, ENT)
COUNT+=1
print(COUNT)
print("model initialization ...")
classifier = Classifier()
initialized = True
print(ENT, DEL)

SensitiveContentClassification_Model = Namespace(
    name="Sensitive Content Classification Model",
    description="Video에 유해한 내용이 있는지 판단하는 모델",
)

SCCM_Input = SensitiveContentClassification_Model.model('Sensitive Content Classification Model Input', {  # Model 객체 생성
    'video': fields.Raw(required=True,
                             description='Video file',
                             type='file')
})

SCCM_Output = SensitiveContentClassification_Model.model('Sensitive Content Classification Model output', {
    'is_sensitive': fields.Boolean(description='Boolean : Is Video Sensitive -> Yes : True|| No : False',
                                required=True,
                                example=True,
                                default=True)
})




# @SensitiveContentClassification_Model.route('/test_response', methods=['GET','POST'])
@SensitiveContentClassification_Model.route('/sensitive_classify', methods=['GET','POST'])
class SCCIV(Resource):
    @SensitiveContentClassification_Model.expect(SCCM_Input)
    @SensitiveContentClassification_Model.response(200,"Success", SCCM_Output)
    
    def test_response(self):
        result = request.get_json()
        print(result)
        return make_response(jsonify({"message": "뭔가 뭔가임.?"}), 200)
        
    def predict_sensitiveness(self,video_path):
    # 여기에 딥러닝 모델을 사용하여 영상의 유해성을 판단하는 코드를 추가하세요.
    # 예를 들어, 가짜 함수를 사용하여 결과를 반환합니다.
        return classifier.classify(video_path)
    def process_video(self):
        # 전달받은 영상 파일을 저장합니다.
        if 'video' in request.files:
            video_file = request.files.get('video', None)
            unique_filename = f"temp_video_{uuid.uuid4().hex}.mp4"
            video_path = os.path.join('./temp', unique_filename) 
            video_file.save(video_path)

            # 영상의 유해성을 판단합니다.
            IsSensitive = self.predict_sensitiveness(video_path)

            # 결과를 JSON 형태로 반환합니다.
            result = {'is_sensitive': IsSensitive}
            
            # 결과를 전달할 서버로 POST 요청을 보냅니다.
            # 여기에 결과를 전달할 서버의 URL을 지정하세요.
            # 예: requests.post('http://result-server.com', json=result)
            
            # 임시로 저장된 영상을 삭제합니다.
            # os.remove(video_path)
            print(result)

            return make_response(jsonify(result), 200)
        else:
            print("!!there's no video in requests!!")
            video = request.form.get('video')  # Retrieve the 'key' parameter
            name = request.form.get('name')  # Retrieve the 'name' parameter
            age = request.form.get('age')  # Retrieve the 'name' parameter
            print(video)
            print(name)
            print(age)
            
            # 요청 헤더(header) 확인
            headers = request.headers
            print("Request Headers:", headers)

            # 요청 데이터 확인
            data = request.data
            print("Request Data:", data)

            # 요청 인자(argument) 확인 (GET 및 POST 요청에서 모두 사용 가능)
            args = request.args
            print("Request Args:", args)

            # POST 요청에서 form 데이터 확인
            form_data = request.form
            print("Form Data:", form_data)

            # 파일 업로드 확인
            files = request.files
            print("Uploaded Files:", files)
            return make_response(jsonify({"fail": "no video in requests"}), 400)
    
    def post(self):
        # video_file = request.files['video']
        return self.process_video()
    
    def get(self):
        return self.test_response()
    
   

