import tenseal as ts

def create_ckks_context():
    context = ts.context(
        scheme=ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
    )
    context.generate_galois_keys()
    context.generate_relin_keys()
    context.global_scale = 2 ** 40
    return context

def encrypt_vector(context, vector):
    return ts.ckks_vector(context, vector)