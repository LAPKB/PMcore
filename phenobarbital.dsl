name = neonatal_phenobarbital
kind = analytical
params = ke, v
states = central
outputs = cp
bolus(iv) -> central
structure = one_compartment
out(cp) = central / v
