// Copyright 2026. All rights reserved. Research and education only.
package cornea

type Config struct {
	Eye         Eye
	Keratoconus Keratoconus
	Edema       Edema
	Numerics    Numerics
	Graft       Graft
}
type Eye struct {
	KMeanD     float64 `json:"kMeanD"`
	CylD       float64 `json:"cylD"`
	CylAxisDeg float64 `json:"cylAxisDeg"`
	Q          float64 `json:"q"`
	CCTUm      float64 `json:"cctUm"`
	PeriphUm   float64 `json:"periphUm"`
	EpiUm      float64 `json:"epiUm"`
	LimbusMm   float64 `json:"limbusMm"`
	IOPMmHg    float64 `json:"iopMmHg"`
	AgeY       float64 `json:"ageY"`
	Stiffness  float64 `json:"stiffness"`
}

type Keratoconus struct {
	Enable     bool    `json:"enable"`
	Stage      float64 `json:"stage"`
	KmaxD      float64 `json:"kmaxD"`
	ThinnestUm float64 `json:"thinnestUm"`
	Alpha      float64 `json:"alpha"`
	XMm        float64 `json:"xMm"`
	YMm        float64 `json:"yMm"`
	WidthMm    float64 `json:"widthMm"`

	kmax, thinnest, alpha float64
}

type Edema struct {
	Enable     bool    `json:"enable"`
	StromaUm   float64 `json:"stromaUm"`
	Epithelial bool    `json:"epithelial"`
	OrganCult  bool    `json:"organCulture"`

	swell float64
}

type Graft struct {
	Enable     bool    `json:"enable"`
	DiamMm     float64 `json:"diamMm"`
	DonorAgeY  float64 `json:"donorAgeY"`
	DonorCCTUm float64 `json:"donorCctUm"`
	ScarFactor float64 `json:"scarFactor"`
	HostKC     bool    `json:"hostKc"`
}
type Numerics struct {
	Rings     int    `json:"rings"`
	Meridians int    `json:"meridians"`
	Boundary  string `json:"boundary"`
}
