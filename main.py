from fastapi import FastAPI
import uvicorn
from telecom_app.api import predict

telecom_app = FastAPI(title='Telecom Project')
telecom_app.include_router(predict.telecom_predicts)

if __name__ == '__main__':
    uvicorn.run(telecom_app, host='127.0.0.1', port=8001)
