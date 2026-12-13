def AV_ratio_plus(datafr):
    combined=datafr.copy();
    combined["V_max"] = combined["W max"] * combined["L max"] * combined["H max"]
    combined["V_min"] = combined["W min"] * combined["L min"] * combined["H min"]
    combined["AV_ratio_max"] = combined["Asum fac"] / combined["V_max"]
    combined["AV_ratio_min"] = combined["Asum fac"] / combined["V_min"]
    #combined=combined.drop(["W max","W min","L max","L min","H max","H min"],axis=1)
    return combined


def AV_ratio(datafr):
    combined=datafr.copy();
    combined["V_max"] = combined["W max"] * combined["L max"] * combined["H max"]
    combined["V_min"] = combined["W min"] * combined["L min"] * combined["H min"]
    combined["AV_ratio_max"] = combined["Asum fac"] / combined["V_max"]
    combined["AV_ratio_min"] = combined["Asum fac"] / combined["V_min"]
    combined=combined.drop(["W max","W min","L max","L min","H max","H min"],axis=1)
    return combined


def Pow_x(datafr):
    combined=datafr.copy();
    combined["POW_A_max_fl"] = combined["A max fl"] **2
    combined["POW_A_max_fl+P_FL_b"] = combined["A max fl"] **2 * combined["P FL b"]
    combined=combined.drop(["A max fl","P FL b"],axis=1)
    return combined


def wall_area_plus(datafr):
    combined=datafr.copy();
    combined["A_wall_max"] = combined["P max ls"] * combined["H max"]
    combined["A_wall_min"] = combined["P min ls"] * combined["H min"]
    #combined=combined.drop(["P max ls","P min ls","H max","H min"],axis=1)
    return combined

