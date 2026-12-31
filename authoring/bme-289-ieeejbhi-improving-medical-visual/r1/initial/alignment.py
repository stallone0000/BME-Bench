from calibration import calibrate, predict, render

def forecast(cal_images,cal_reports,reports):
    f = predict(reports,calibrate(cal_images,cal_reports))
    return render(f).sum(1).clip(0,.8)
