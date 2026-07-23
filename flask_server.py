from flask import Flask, request, jsonify
from flask_restx import Resource, Api
import os
import shutil
from flaskNamespace import SensitiveContentClassification_Model

os.environ['CUDA_VISIBLE_DEVICES'] = ''

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024
api = Api(
    app,
    version='1.0',
    title="SCDIV API Server",
    description="SCDIV API Server!",
    # terms_url="/",
    contact="jinminer58@google.com",
    # license="MIT"
)

api.add_namespace(SensitiveContentClassification_Model, '/process_video')


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=9090)
    


