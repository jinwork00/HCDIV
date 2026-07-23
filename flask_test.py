import requests

# Flask 서버의 주소
server_url = 'http://117.16.244.159:8867/process_video/sensitive_classify'  # 예시 URL, 실제 서버의 주소로 변경해야 합니다.

# 업로드할 동영상 파일
video_file_path = './temp/demo.mp4'  # 실제 비디오 파일의 경로로 변경해야 합니다.

# 파일 업로드 시 필요한 데이터 설정
files = {'video_file': open(video_file_path, 'rb')}  # 파일 업로드를 위해 딕셔너리 형태로 파일 경로를 전달합니다.

# POST 요청 보내기
response = requests.post(f'{server_url}', files=files)

# 응답 확인
if response.status_code == 200:
    result = response.json()  # 응답의 JSON 데이터를 파싱합니다.
    print('서버 응답:', result)
else:
    print('요청 실패:', response.status_code)
