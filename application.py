from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as pt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

scc=pickle.load(open('Models/s.pkl', 'rb'))
l=pickle.load(open('Models/l.pkl', 'rb'))

application=Flask(__name__)
app=application

@app.route('/')
def hello():
    return render_template('Index.html')

@app.route('/predict', methods=['GET', "POST"])
def predict():
    if request.method=='POST':
        MedInc = float(request.form.get('MedInc'))
        HouseAge = float(request.form.get('HouseAge'))
        AveRooms = float(request.form.get('AveRooms'))
        AveBedrms = float(request.form.get('AveBedrms'))
        Population = float(request.form.get('Population'))
        AveOccup = float(request.form.get('AveOccup'))
        Latitude = float(request.form.get('Latitude'))
        Longitude = float(request.form.get('Longitude'))
    
        new = scc.transform([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]])
    
        result=l.predict(new)
        return render_template('home.html', results=result[0])
        
        
    else:
        return render_template('home.html')
    

if __name__== "__main__":
    app.run(host='0.0.0.0')

