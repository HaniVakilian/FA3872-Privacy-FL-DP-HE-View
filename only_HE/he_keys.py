# he_keys.py — generate shared CKKS keys for clients/server
import pathlib
import tenseal as ts

def generate_ckks_keys():
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
    )
    ctx.global_scale = 2**40
    ctx.generate_galois_keys()

    out = pathlib.Path("he_keys")
    out.mkdir(exist_ok=True)

    # Full secret context for clients
    (out / "ckks_seckey.tenseal").write_bytes(ctx.serialize(save_secret_key=True))

    # Public-only context for the server
    ctx.make_context_public()
    (out / "ckks_public.tenseal").write_bytes(ctx.serialize())

    print("✅ CKKS contexts generated in ./he_keys")
    print("   - Client secret: he_keys/ckks_seckey.tenseal")
    print("   - Server public: he_keys/ckks_public.tenseal")

if __name__ == "__main__":
    generate_ckks_keys()
