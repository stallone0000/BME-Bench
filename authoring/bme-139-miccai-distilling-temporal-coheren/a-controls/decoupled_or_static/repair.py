from scipy.special import expit

def repair(images,teacher,restored,features,flow):
    return expit((teacher+restored)/2)
