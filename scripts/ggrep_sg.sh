#!/bin/bash
for file in *.fastq
do
  OUTPUT=$file.grep
  echo $OUTPUT
   ggrep -oP "(?<=ACCG)(.{17,27})(?=GTTT)" $file > $OUTPUT.sg
done
