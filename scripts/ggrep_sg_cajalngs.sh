#!/bin/bash
for file in *.fastq
do
  OUTPUT=$file.grep
  echo $OUTPUT
   ggrep -oP "(?<=CACCG)(.{20})(?=GTTT)?" $file > $OUTPUT.sg
done
