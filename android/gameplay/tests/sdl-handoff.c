// SPDX-License-Identifier: GPL-3.0-or-later
#include <android/log.h>
#include <stdio.h>
#include <string.h>
int SDL_main(int argc, char **argv) {
  if (argc != 7 || strcmp(argv[1], "--disc") || strcmp(argv[3], "--nand") ||
      strcmp(argv[5], "--settings") || argv[2][0]!='/' || argv[4][0]!='/' || argv[6][0]!='/') {
    __android_log_print(6,"FaceShipSetupFixture","Invalid handoff argc=%d",argc); return 1;
  }
  char path[1024];
  if (snprintf(path,sizeof(path),"%s/files/sample.txt",argv[2]) >= sizeof(path)) return 2;
  FILE *data=fopen(path,"r");
  char line[64];
  if (!data || !fgets(line,sizeof(line),data) || strcmp(line,"fixture only\n")) return 3;
  fclose(data);
  FILE *settings=fopen(argv[6],"r");
  if (!settings) return 4;
  fclose(settings);
  if (snprintf(path,sizeof(path),"%s/synthetic-save",argv[4]) >= sizeof(path)) return 5;
  FILE *save=fopen(path,"r");
  if (save) {
    fclose(save); __android_log_print(4,"FaceShipSetupFixture","Verified SDL args and preserved the fixture save");
  } else {
    save=fopen(path,"w"); if (!save) return 6; fputs("fixture only\n",save); fclose(save);
    __android_log_print(4,"FaceShipSetupFixture","Verified SDL args and created a fixture save");
  }
  return 0;
}
