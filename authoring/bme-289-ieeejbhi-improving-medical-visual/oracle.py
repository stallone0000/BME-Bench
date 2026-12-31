def propose(cal_images,cal_reports,images,reports):
    model=calibrate(cal_images,cal_reports)
    prior=predict(reports,model)
    return encode(*infer(images,prior),prior)
