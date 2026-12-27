{ lib, stdenv, fetchurl, patchelf, makeWrapper }:

let
  version = "0.1.18";
  release = {
    x86_64-linux = {
      arch = "x64";
      sha256 = "f0e117ca1fd9319a6161db432f99db7f51ef26d59e1efdb5dd3001eab97f75b2";
    };
    aarch64-linux = {
      arch = "arm64";
      sha256 = "2ca70437fa3e5ab01db0c9f97a8d4a8e9cd5f774815522816536f1ba6ed09bb5";
    };
  }.${stdenv.hostPlatform.system};
  runtimeLibs = lib.makeLibraryPath [ stdenv.cc.cc.lib ];
in
stdenv.mkDerivation {
  pname = "t3-code";
  inherit version;
  src = fetchurl {
    url = "https://github.com/pingdotgg/t3code/releases/download/v${version}/t3-${version}-linux-${release.arch}.tar.gz";
    inherit (release) sha256;
  };
  nativeBuildInputs = [ patchelf makeWrapper ];
  # Keep the embedded application and its adjacent native modules and web assets together.
  dontConfigure = true;
  dontBuild = true;
  dontFixup = true;
  installPhase = ''
    runHook preInstall
    mkdir -p "$out/libexec/t3" "$out/bin"
    cp -a . "$out/libexec/t3/"
    patchelf --set-interpreter "${stdenv.cc.bintools.dynamicLinker}" \
      --set-rpath '${runtimeLibs}:$ORIGIN/lib' "$out/libexec/t3/t3"
    makeWrapper "$out/libexec/t3/t3" "$out/bin/t3" \
      --prefix LD_LIBRARY_PATH : "${runtimeLibs}"
    runHook postInstall
  '';
  meta = {
    mainProgram = "t3";
    platforms = [ "x86_64-linux" "aarch64-linux" ];
  };
}
