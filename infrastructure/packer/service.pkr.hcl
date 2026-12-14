locals {
  venv = "/opt/colors-of-meaning"
}

source "docker" "colors-of-meaning-service" {
  changes     = ["USER 1000:1000", "WORKDIR /home/runner", "EXPOSE 8000", "CMD [\"${local.venv}/bin/colors-of-meaning\"]"]
  commit      = "true"
  image       = "debian:12-slim"
  run_command = ["-d", "-i", "-t", "--name", "packer-service", "{{.Image}}", "/bin/bash"]
}

variable "whl" {
  type = string
}

variable "version" {
  type = string
}

build {
  sources = ["source.docker.colors-of-meaning-service"]

  provisioner "shell" {
    inline = [
      "groupadd -g 1000 runner",
      "useradd -u 1000 -g 1000 -m runner"
    ]
  }

  provisioner "shell" {
    script = "bin/setup-image-requirements"
  }

  provisioner "ansible" {
    extra_arguments = ["--extra-vars", "ansible_host=packer-service ansible_connection=docker"]
    playbook_file   = "infrastructure/ansible/playbook-service.yml"
    user            = "root"
  }

  provisioner "file" {
    source      = "dist/${var.whl}"
    destination = "/tmp/${var.whl}"
  }

  provisioner "file" {
    source      = "build/service-requirements.txt"
    destination = "/tmp/service-requirements.txt"
  }

  provisioner "shell" {
    environment_vars = ["PIP_NO_CACHE_DIR=1"]
    inline = [
      "python3 -m venv ${local.venv}",
      "${local.venv}/bin/pip install --no-cache-dir --require-hashes --no-deps --requirement /tmp/service-requirements.txt",
      "${local.venv}/bin/pip install --no-cache-dir --no-deps /tmp/${var.whl}",
      "${local.venv}/bin/pip check",
      "${local.venv}/bin/python -m pip uninstall --yes pip",
      "rm /tmp/${var.whl} /tmp/service-requirements.txt"
    ]
  }

  post-processor "docker-tag" {
    repository = "svanosselaer/colors-of-meaning-service"
    tags       = ["latest", var.version]
  }
}
