from pathlib import Path
p=Path('preprocessing/norm_ss_coregistration.py')
s=p.read_text().replace('    if len(cavity):','''    radius_mm = (len(cavity)*h.prod()*.75/np.pi)**(1/3)
    # Smaller resections usually release less mass effect.
    expansion = np.interp(radius_mm,[8.,13.],[.15,.17])
    if len(cavity):''').replace('.17*r*np.exp','expansion*r*np.exp').replace('    radius = (len(cavity)*h.prod()*.75/np.pi)**(1/3)','    radius = radius_mm')
p.write_text(s)
