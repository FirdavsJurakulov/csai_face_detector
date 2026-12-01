"""Create short-lived local TLS credentials and the iPhone trust profile."""

from pathlib import Path
import plistlib
import shutil
import subprocess
from uuid import NAMESPACE_URL, uuid5

from .server import local_address

ROOT_NAME = "CSAI-3210 Local Demo Root"


def create_tls(args):
    address = local_address(args.host)
    fallback = Path("C:/Program Files/Git/mingw64/bin/openssl.exe")
    openssl = args.openssl or shutil.which("openssl") or (fallback if fallback.exists() else None)
    if openssl is None:
        raise ValueError("OpenSSL is required. Use Git for Windows or specify --openssl.")
    folder = args.tls_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)

    def run(*parts):
        process = subprocess.run(
            [str(openssl), *parts], cwd=folder, capture_output=True, text=True, check=False,
        )
        if process.returncode:
            raise ValueError(f"OpenSSL failed: {process.stderr.strip()}")

    root = folder / "root.pem"
    if not root.exists():
        (folder / "root.cnf").write_text(
            "[req]\nprompt = no\ndistinguished_name = dn\nx509_extensions = root_ca\n"
            f"[dn]\nCN = {ROOT_NAME}\n"
            "[root_ca]\nbasicConstraints = critical,CA:TRUE,pathlen:0\n"
            "keyUsage = critical,keyCertSign,cRLSign\nsubjectKeyIdentifier = hash\n",
            encoding="ascii",
        )
        run("req", "-x509", "-nodes", "-newkey", "rsa:2048", "-sha256", "-days", "30",
            "-config", "root.cnf", "-keyout", "root-key.pem", "-out", "root.pem")
    (folder / "server.cnf").write_text(
        "[req]\nprompt = no\ndistinguished_name = dn\n"
        f"[dn]\nCN = {address}\n"
        "[server]\nbasicConstraints = critical,CA:FALSE\n"
        "keyUsage = critical,digitalSignature,keyEncipherment\nextendedKeyUsage = serverAuth\n"
        f"subjectAltName = IP:{address}\n",
        encoding="ascii",
    )
    run("req", "-new", "-nodes", "-newkey", "rsa:2048", "-config", "server.cnf",
        "-keyout", "server-key.pem", "-out", "server.csr")
    run("x509", "-req", "-in", "server.csr", "-CA", "root.pem", "-CAkey", "root-key.pem",
        "-CAcreateserial", "-sha256", "-days", "14", "-extfile", "server.cnf",
        "-extensions", "server", "-out", "server.pem")
    run("verify", "-CAfile", "root.pem", "-verify_ip", str(address), "server.pem")
    run("x509", "-in", "root.pem", "-outform", "DER", "-out", "root.cer")

    certificate = (folder / "root.cer").read_bytes()
    root_id = root.read_text(encoding="ascii")
    prefix = "local.csai3210.demo"
    profile = {
        "PayloadDisplayName": ROOT_NAME, "PayloadOrganization": "CSAI-3210",
        "PayloadIdentifier": prefix, "PayloadType": "Configuration", "PayloadVersion": 1,
        "PayloadUUID": str(uuid5(NAMESPACE_URL, root_id + "/profile")).upper(),
        "PayloadDescription": "Trusts the short-lived local HTTPS certificate for the iPhone class demo.",
        "PayloadContent": [{
            "PayloadType": "com.apple.security.root", "PayloadVersion": 1,
            "PayloadIdentifier": prefix + ".root",
            "PayloadUUID": str(uuid5(NAMESPACE_URL, root_id + "/root")).upper(),
            "PayloadDisplayName": ROOT_NAME, "PayloadCertificateFileName": "root.cer",
            "PayloadContent": certificate,
        }],
    }
    (folder / "iphone-trust.mobileconfig").write_bytes(plistlib.dumps(profile))
    print(f"Created TLS for {address} at {folder}. Run share-certificate to transfer the public profile.")
